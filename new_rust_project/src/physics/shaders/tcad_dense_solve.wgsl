@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> work: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let n = params[0];
    for (var row = 0u; row < n; row = row + 1u) {
        var row_scale = 0.0;
        for (var column = 0u; column < n; column = column + 1u) {
            row_scale = max(row_scale, abs(matrix[row * n + column]));
        }
        if (row_scale <= 1e-30) {
            work[2u * n] = 1.0;
            return;
        }
        for (var column = 0u; column < n; column = column + 1u) {
            matrix[row * n + column] /= row_scale;
        }
        work[row] /= row_scale;
    }

    for (var pivot_column = 0u; pivot_column < n; pivot_column = pivot_column + 1u) {
        var pivot_row = pivot_column;
        var pivot_size = abs(matrix[pivot_row * n + pivot_column]);
        for (var row = pivot_column + 1u; row < n; row = row + 1u) {
            let candidate = abs(matrix[row * n + pivot_column]);
            if (candidate > pivot_size) {
                pivot_size = candidate;
                pivot_row = row;
            }
        }
        if (pivot_size <= 1e-7) {
            work[2u * n] = 1.0;
            return;
        }
        if (pivot_row != pivot_column) {
            for (var column = 0u; column < n; column = column + 1u) {
                let first = matrix[pivot_column * n + column];
                matrix[pivot_column * n + column] = matrix[pivot_row * n + column];
                matrix[pivot_row * n + column] = first;
            }
            let rhs = work[pivot_column];
            work[pivot_column] = work[pivot_row];
            work[pivot_row] = rhs;
        }
        let pivot = matrix[pivot_column * n + pivot_column];
        for (var row = pivot_column + 1u; row < n; row = row + 1u) {
            let factor = matrix[row * n + pivot_column] / pivot;
            matrix[row * n + pivot_column] = 0.0;
            for (var column = pivot_column + 1u; column < n; column = column + 1u) {
                matrix[row * n + column] -= factor * matrix[pivot_column * n + column];
            }
            work[row] -= factor * work[pivot_column];
        }
    }

    for (var reverse = 0u; reverse < n; reverse = reverse + 1u) {
        let row = n - reverse - 1u;
        var value = work[row];
        for (var column = row + 1u; column < n; column = column + 1u) {
            value -= matrix[row * n + column] * work[n + column];
        }
        let diagonal = matrix[row * n + row];
        if (abs(diagonal) <= 1e-7) {
            work[2u * n] = 1.0;
            return;
        }
        work[n + row] = value / diagonal;
    }
    work[2u * n] = 0.0;
}
