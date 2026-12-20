use crate::tcad::{TcadError, TcadPreconditioner};

#[derive(Debug, Clone)]
pub struct TcadCsrMatrix {
    dimension: usize,
    row_offsets: Vec<usize>,
    column_indices: Vec<usize>,
    values: Vec<f32>,
}

impl TcadCsrMatrix {
    pub fn new(
        dimension: usize,
        row_offsets: Vec<usize>,
        column_indices: Vec<usize>,
        values: Vec<f32>,
    ) -> Result<Self, TcadError> {
        if dimension == 0
            || row_offsets.len() != dimension + 1
            || row_offsets.first() != Some(&0)
            || row_offsets.last() != Some(&values.len())
            || row_offsets
                .windows(2)
                .any(|pair| pair[0] > pair[1] || pair[1] > values.len())
            || column_indices.len() != values.len()
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(TcadError::InvalidModel(
                "Некорректное CSR-представление матрицы TCAD".into(),
            ));
        }
        for row in 0..dimension {
            let range = row_offsets[row]..row_offsets[row + 1];
            if range.start > range.end
                || column_indices[range.clone()]
                    .iter()
                    .any(|column| *column >= dimension)
                || column_indices[range.clone()]
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
            {
                return Err(TcadError::InvalidModel(format!(
                    "CSR-строка {row} содержит неверные/несортированные индексы"
                )));
            }
        }
        Ok(Self {
            dimension,
            row_offsets,
            column_indices,
            values,
        })
    }

    fn diagonal_positions(&self) -> Result<Vec<usize>, TcadError> {
        (0..self.dimension)
            .map(|row| {
                let columns =
                    &self.column_indices[self.row_offsets[row]..self.row_offsets[row + 1]];
                columns
                    .binary_search(&row)
                    .map(|offset| self.row_offsets[row] + offset)
                    .map_err(|_| {
                        TcadError::InvalidModel(format!(
                            "В CSR-матрице отсутствует диагональ строки {row}"
                        ))
                    })
            })
            .collect()
    }

    fn multiply(&self, vector: &[f32]) -> Vec<f32> {
        (0..self.dimension)
            .map(|row| {
                (self.row_offsets[row]..self.row_offsets[row + 1])
                    .map(|entry| self.values[entry] * vector[self.column_indices[entry]])
                    .sum()
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct Ilu0Preconditioner {
    matrix: TcadCsrMatrix,
    diagonal: Vec<usize>,
}

impl Ilu0Preconditioner {
    pub fn factor(matrix: TcadCsrMatrix) -> Result<Self, TcadError> {
        let diagonal = matrix.diagonal_positions()?;
        let mut factors = matrix.values.clone();
        let n = matrix.dimension;
        for row in 0..n {
            let start = matrix.row_offsets[row];
            let end = matrix.row_offsets[row + 1];
            for entry in start..end {
                let pivot_row = matrix.column_indices[entry];
                if pivot_row >= row {
                    break;
                }
                let pivot = factors[diagonal[pivot_row]];
                if pivot.abs() <= f32::MIN_POSITIVE {
                    return Err(TcadError::InvalidModel(format!(
                        "ILU(0): нулевой pivot в строке {pivot_row}"
                    )));
                }
                let multiplier = factors[entry] / pivot;
                factors[entry] = multiplier;
                for upper in diagonal[pivot_row] + 1..matrix.row_offsets[pivot_row + 1] {
                    let column = matrix.column_indices[upper];
                    if let Ok(offset) = matrix.column_indices[start..end].binary_search(&column) {
                        factors[start + offset] -= multiplier * factors[upper];
                    }
                }
            }
            if factors[diagonal[row]].abs() <= f32::MIN_POSITIVE {
                return Err(TcadError::InvalidModel(format!(
                    "ILU(0): вырожденный pivot в строке {row}"
                )));
            }
        }
        Ok(Self {
            matrix: TcadCsrMatrix {
                values: factors,
                ..matrix
            },
            diagonal,
        })
    }
}

impl TcadPreconditioner for Ilu0Preconditioner {
    fn apply(&self, residual: &[f32], _iteration: usize) -> Result<Vec<f32>, TcadError> {
        let n = self.matrix.dimension;
        if residual.len() != n || residual.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::InvalidState(
                "ILU(0) получил невязку неверной размерности".into(),
            ));
        }
        let mut solution = residual.to_vec();
        for row in 0..n {
            for entry in self.matrix.row_offsets[row]..self.diagonal[row] {
                solution[row] -=
                    self.matrix.values[entry] * solution[self.matrix.column_indices[entry]];
            }
        }
        for row in (0..n).rev() {
            for entry in self.diagonal[row] + 1..self.matrix.row_offsets[row + 1] {
                solution[row] -=
                    self.matrix.values[entry] * solution[self.matrix.column_indices[entry]];
            }
            solution[row] /= self.matrix.values[self.diagonal[row]];
        }
        Ok(solution)
    }
}

#[derive(Debug, Clone)]
pub struct AggregationAmgPreconditioner {
    matrix: TcadCsrMatrix,
    diagonal: Vec<f32>,
    aggregate_of: Vec<usize>,
    coarse_matrix: Vec<f32>,
    coarse_dimension: usize,
    damping: f32,
}

impl AggregationAmgPreconditioner {
    pub fn build(matrix: TcadCsrMatrix, damping: f32) -> Result<Self, TcadError> {
        if !damping.is_finite() || !(0.0..1.0).contains(&damping) {
            return Err(TcadError::InvalidModel(
                "AMG damping должен быть в интервале (0, 1)".into(),
            ));
        }
        let diagonal_positions = matrix.diagonal_positions()?;
        let diagonal = diagonal_positions
            .iter()
            .map(|position| matrix.values[*position])
            .collect::<Vec<_>>();
        if diagonal
            .iter()
            .any(|value| value.abs() <= f32::MIN_POSITIVE)
        {
            return Err(TcadError::InvalidModel(
                "AMG требует ненулевые диагональные элементы".into(),
            ));
        }
        let target_coarse_dimension = matrix.dimension.min(128);
        let group_size = matrix.dimension.div_ceil(target_coarse_dimension);
        let coarse_dimension = matrix.dimension.div_ceil(group_size);
        let aggregate_of = (0..matrix.dimension)
            .map(|index| (index / group_size).min(coarse_dimension - 1))
            .collect::<Vec<_>>();
        let mut coarse_matrix = vec![0.0; coarse_dimension * coarse_dimension];
        for row in 0..matrix.dimension {
            for entry in matrix.row_offsets[row]..matrix.row_offsets[row + 1] {
                let coarse_row = aggregate_of[row];
                let coarse_column = aggregate_of[matrix.column_indices[entry]];
                coarse_matrix[coarse_row * coarse_dimension + coarse_column] +=
                    matrix.values[entry];
            }
        }
        Ok(Self {
            matrix,
            diagonal,
            aggregate_of,
            coarse_matrix,
            coarse_dimension,
            damping,
        })
    }

    fn smooth(&self, residual: &[f32]) -> Vec<f32> {
        residual
            .iter()
            .zip(&self.diagonal)
            .map(|(value, diagonal)| self.damping * value / diagonal)
            .collect()
    }
}

impl TcadPreconditioner for AggregationAmgPreconditioner {
    fn apply(&self, residual: &[f32], _iteration: usize) -> Result<Vec<f32>, TcadError> {
        let n = self.matrix.dimension;
        if residual.len() != n || residual.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::InvalidState(
                "AMG получил невязку неверной размерности".into(),
            ));
        }
        let mut solution = self.smooth(residual);
        let product = self.matrix.multiply(&solution);
        let mut coarse_rhs = vec![0.0; self.coarse_dimension];
        for index in 0..n {
            coarse_rhs[self.aggregate_of[index]] += residual[index] - product[index];
        }
        let coarse_correction = solve_dense(
            self.coarse_matrix.clone(),
            coarse_rhs,
            self.coarse_dimension,
        )?;
        for index in 0..n {
            solution[index] += coarse_correction[self.aggregate_of[index]];
        }
        let product = self.matrix.multiply(&solution);
        for index in 0..n {
            solution[index] +=
                self.damping * (residual[index] - product[index]) / self.diagonal[index];
        }
        Ok(solution)
    }
}

fn solve_dense(
    mut matrix: Vec<f32>,
    mut rhs: Vec<f32>,
    dimension: usize,
) -> Result<Vec<f32>, TcadError> {
    for column in 0..dimension {
        let pivot_row = (column..dimension)
            .max_by(|left, right| {
                matrix[*left * dimension + column]
                    .abs()
                    .total_cmp(&matrix[*right * dimension + column].abs())
            })
            .unwrap_or(column);
        let pivot = matrix[pivot_row * dimension + column];
        if pivot.abs() <= f32::MIN_POSITIVE || !pivot.is_finite() {
            return Err(TcadError::InvalidModel(
                "AMG coarse system вырождена".into(),
            ));
        }
        if pivot_row != column {
            for j in column..dimension {
                matrix.swap(column * dimension + j, pivot_row * dimension + j);
            }
            rhs.swap(column, pivot_row);
        }
        let pivot = matrix[column * dimension + column];
        for row in column + 1..dimension {
            let factor = matrix[row * dimension + column] / pivot;
            matrix[row * dimension + column] = 0.0;
            for j in column + 1..dimension {
                matrix[row * dimension + j] -= factor * matrix[column * dimension + j];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    for row in (0..dimension).rev() {
        for column in row + 1..dimension {
            rhs[row] -= matrix[row * dimension + column] * rhs[column];
        }
        rhs[row] /= matrix[row * dimension + row];
    }
    Ok(rhs)
}

/// Adapter for a trained GNN that maps normalized Newton residuals to corrections.
pub struct GnnTcadPreconditioner<F>
where
    F: Fn(&[f32], usize) -> Result<Vec<f32>, String>,
{
    inference: F,
}

impl<F> GnnTcadPreconditioner<F>
where
    F: Fn(&[f32], usize) -> Result<Vec<f32>, String>,
{
    pub fn new(inference: F) -> Self {
        Self { inference }
    }
}

impl<F> TcadPreconditioner for GnnTcadPreconditioner<F>
where
    F: Fn(&[f32], usize) -> Result<Vec<f32>, String>,
{
    fn apply(&self, residual: &[f32], iteration: usize) -> Result<Vec<f32>, TcadError> {
        let correction = (self.inference)(residual, iteration)
            .map_err(|error| TcadError::Gpu(format!("GNN предобуславливатель: {error}")))?;
        if correction.len() != residual.len() || correction.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::InvalidState(
                "GNN предобуславливатель вернул неверную поправку".into(),
            ));
        }
        Ok(correction)
    }
}

#[derive(Debug, Clone)]
pub struct AndersonAccelerator {
    depth: usize,
    history: Vec<(Vec<f32>, Vec<f32>)>,
}

impl AndersonAccelerator {
    pub fn new(depth: usize) -> Result<Self, TcadError> {
        if depth == 0 {
            return Err(TcadError::InvalidModel(
                "Глубина Anderson acceleration должна быть > 0".into(),
            ));
        }
        Ok(Self {
            depth,
            history: Vec::new(),
        })
    }

    pub fn accelerate(&mut self, current: &[f32], fixed_point: &[f32]) -> Option<Vec<f32>> {
        if current.len() != fixed_point.len()
            || current.is_empty()
            || current
                .iter()
                .chain(fixed_point)
                .any(|value| !value.is_finite())
        {
            return None;
        }
        self.history.push((current.to_vec(), fixed_point.to_vec()));
        if self.history.len() > self.depth {
            self.history.remove(0);
        }
        let count = self.history.len();
        if count < 2 {
            return None;
        }
        let residuals = self
            .history
            .iter()
            .map(|(x, g)| x.iter().zip(g).map(|(x, g)| g - x).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let dimension = count + 1;
        let mut system = vec![0.0f32; dimension * dimension];
        let mut rhs = vec![0.0f32; dimension];
        rhs[count] = 1.0;
        let mut trace = 0.0;
        for row in 0..count {
            for column in 0..count {
                let dot = residuals[row]
                    .iter()
                    .zip(&residuals[column])
                    .map(|(left, right)| left * right)
                    .sum::<f32>();
                system[row * dimension + column] = dot;
                if row == column {
                    trace += dot;
                }
            }
            system[row * dimension + count] = 1.0;
            system[count * dimension + row] = 1.0;
        }
        let regularization = (trace / count as f32).max(1.0) * 1e-7;
        for index in 0..count {
            system[index * dimension + index] += regularization;
        }
        let coefficients = solve_dense(system, rhs, dimension).ok()?;
        let mut mixed = vec![0.0; current.len()];
        for (history_index, (_, fixed)) in self.history.iter().enumerate() {
            for (value, fixed_value) in mixed.iter_mut().zip(fixed) {
                *value += coefficients[history_index] * fixed_value;
            }
        }
        mixed.iter().all(|value| value.is_finite()).then_some(mixed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> TcadCsrMatrix {
        TcadCsrMatrix::new(
            3,
            vec![0, 2, 5, 7],
            vec![0, 1, 0, 1, 2, 1, 2],
            vec![4.0, 1.0, 2.0, 3.0, 1.0, 1.0, 2.0],
        )
        .unwrap()
    }

    #[test]
    fn ilu0_applies_sparse_triangular_factors() {
        let matrix = matrix();
        let expected = vec![1.0, -2.0, 3.0];
        let rhs = matrix.multiply(&expected);
        let ilu = Ilu0Preconditioner::factor(matrix).unwrap();
        let actual = ilu.apply(&rhs, 0).unwrap();
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn aggregation_amg_reduces_residual() {
        let matrix = matrix();
        let rhs = vec![1.0, 2.0, 3.0];
        let amg = AggregationAmgPreconditioner::build(matrix.clone(), 0.65).unwrap();
        let correction = amg.apply(&rhs, 0).unwrap();
        let residual = matrix
            .multiply(&correction)
            .iter()
            .zip(rhs)
            .map(|(actual, expected)| actual - expected)
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!(residual < 1e-4);
    }

    #[test]
    fn aggregation_amg_handles_a_coarsened_system() {
        let dimension = 129;
        let matrix = TcadCsrMatrix::new(
            dimension,
            (0..=dimension).collect(),
            (0..dimension).collect(),
            (0..dimension)
                .map(|index| 1.0 + index as f32 / dimension as f32)
                .collect(),
        )
        .unwrap();
        let rhs = vec![1.0; dimension];
        let amg = AggregationAmgPreconditioner::build(matrix.clone(), 0.65).unwrap();
        let correction = amg.apply(&rhs, 0).unwrap();
        let residual = matrix
            .multiply(&correction)
            .iter()
            .zip(rhs)
            .map(|(actual, expected)| actual - expected)
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!(residual < (dimension as f32).sqrt());
    }

    #[test]
    fn gnn_adapter_checks_prediction_shape_and_values() {
        let preconditioner = GnnTcadPreconditioner::new(|residual: &[f32], _| {
            Ok(residual.iter().map(|value| value * 0.5).collect())
        });
        assert_eq!(preconditioner.apply(&[2.0, -4.0], 0).unwrap(), [1.0, -2.0]);
    }

    #[test]
    fn anderson_accelerator_returns_finite_mixed_iterate() {
        let mut anderson = AndersonAccelerator::new(3).unwrap();
        assert!(anderson.accelerate(&[0.0, 0.0], &[1.0, 0.5]).is_none());
        let accelerated = anderson.accelerate(&[1.0, 0.5], &[1.5, 1.0]).unwrap();
        assert_eq!(accelerated.len(), 2);
        assert!(accelerated.iter().all(|value| value.is_finite()));
    }
}
