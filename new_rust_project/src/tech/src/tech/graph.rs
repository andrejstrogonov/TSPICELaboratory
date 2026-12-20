//! Графовая база данных тех-модели в памяти.
//!
//! Узлы: материалы, операции, маршруты, партии, джобы, логи, артефакты.
//! Рёбра: шаг маршрута (Route → Operation с позицией), материал операции
//! (Operation → Material), партия → маршрут, джоба → партия/маршрут,
//! джоба → лог/артефакт.
//!
//! Граф строится из SQLite (`TechGraph::from_store`) и может повторно
//! синхронизироваться (`sync_from_store`); SQLite остаётся персистентностью.

use std::collections::{HashMap, HashSet, VecDeque};

use super::materials::Material;
use super::model::{Artifact, Batch, Job, JobLog, Operation, Route, TechError};
use super::store::TechStore;

pub type NodeId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    Material,
    Operation,
    Route,
    Batch,
    Job,
    Log,
    Artifact,
}

impl NodeKind {
    pub const ALL: [NodeKind; 7] = [
        NodeKind::Material,
        NodeKind::Operation,
        NodeKind::Route,
        NodeKind::Batch,
        NodeKind::Job,
        NodeKind::Log,
        NodeKind::Artifact,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            NodeKind::Material => "material",
            NodeKind::Operation => "operation",
            NodeKind::Route => "route",
            NodeKind::Batch => "batch",
            NodeKind::Job => "job",
            NodeKind::Log => "log",
            NodeKind::Artifact => "artifact",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            NodeKind::Material => "Материал",
            NodeKind::Operation => "Операция",
            NodeKind::Route => "Маршрут",
            NodeKind::Batch => "Партия",
            NodeKind::Job => "Джоба",
            NodeKind::Log => "Лог",
            NodeKind::Artifact => "Артефакт",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Route → Operation, `position` — номер шага в маршруте.
    RouteStep,
    /// Operation → Material.
    UsesMaterial,
    /// Batch → Route.
    BatchRoute,
    /// Job → Batch.
    JobBatch,
    /// Job → Route.
    JobRoute,
    /// Job → Log.
    JobLog,
    /// Job → Artifact.
    JobArtifact,
}

impl EdgeKind {
    pub const ALL: [EdgeKind; 7] = [
        EdgeKind::RouteStep,
        EdgeKind::UsesMaterial,
        EdgeKind::BatchRoute,
        EdgeKind::JobBatch,
        EdgeKind::JobRoute,
        EdgeKind::JobLog,
        EdgeKind::JobArtifact,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            EdgeKind::RouteStep => "route_step",
            EdgeKind::UsesMaterial => "uses_material",
            EdgeKind::BatchRoute => "batch_route",
            EdgeKind::JobBatch => "job_batch",
            EdgeKind::JobRoute => "job_route",
            EdgeKind::JobLog => "job_log",
            EdgeKind::JobArtifact => "job_artifact",
        }
    }
}

/// Данные узла графа — сущности тех-модели.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelNode {
    Material(Material),
    Operation(Operation),
    Route(Route),
    Batch(Batch),
    Job(Job),
    Log(JobLog),
    Artifact(Artifact),
}

impl ModelNode {
    pub fn kind(&self) -> NodeKind {
        match self {
            ModelNode::Material(_) => NodeKind::Material,
            ModelNode::Operation(_) => NodeKind::Operation,
            ModelNode::Route(_) => NodeKind::Route,
            ModelNode::Batch(_) => NodeKind::Batch,
            ModelNode::Job(_) => NodeKind::Job,
            ModelNode::Log(_) => NodeKind::Log,
            ModelNode::Artifact(_) => NodeKind::Artifact,
        }
    }

    /// Идентификатор сущности в SQLite.
    pub fn key(&self) -> i64 {
        match self {
            ModelNode::Material(m) => m.id,
            ModelNode::Operation(o) => o.id,
            ModelNode::Route(r) => r.id,
            ModelNode::Batch(b) => b.id,
            ModelNode::Job(j) => j.id,
            ModelNode::Log(l) => l.id,
            ModelNode::Artifact(a) => a.id,
        }
    }

    pub fn display_name(&self) -> &str {
        match self {
            ModelNode::Material(m) => &m.name,
            ModelNode::Operation(o) => &o.name,
            ModelNode::Route(r) => &r.name,
            ModelNode::Batch(b) => &b.lot,
            ModelNode::Job(j) => &j.name,
            ModelNode::Log(l) => &l.message,
            ModelNode::Artifact(a) => &a.filename,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphNode {
    pub id: NodeId,
    pub node: ModelNode,
}

impl GraphNode {
    pub fn kind(&self) -> NodeKind {
        self.node.kind()
    }

    pub fn key(&self) -> i64 {
        self.node.key()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphEdge {
    pub from: NodeId,
    pub to: NodeId,
    pub kind: EdgeKind,
    pub position: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub nodes: usize,
    pub edges: usize,
    pub materials: usize,
    pub operations: usize,
    pub routes: usize,
    pub batches: usize,
    pub jobs: usize,
    pub logs: usize,
    pub artifacts: usize,
    pub route_steps: usize,
    pub uses_material: usize,
}

impl GraphStats {
    pub fn summary(&self) -> String {
        format!(
            "граф: {} узлов / {} рёбер (материалы {}, операции {}, маршруты {}, партии {}, джобы {}, логи {}, артефакты {}; шагов {}, связей с материалом {})",
            self.nodes,
            self.edges,
            self.materials,
            self.operations,
            self.routes,
            self.batches,
            self.jobs,
            self.logs,
            self.artifacts,
            self.route_steps,
            self.uses_material
        )
    }
}

/// Минимальная графовая БД в памяти: типизированные узлы и рёбра,
/// индексы по (тип, id сущности) и смежности для обходов.
#[derive(Debug, Clone, Default)]
pub struct TechGraph {
    nodes: Vec<GraphNode>,
    index: HashMap<(NodeKind, i64), NodeId>,
    edges: Vec<GraphEdge>,
    outgoing: HashMap<NodeId, Vec<usize>>,
    incoming: HashMap<NodeId, Vec<usize>>,
}

impl TechGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Полная синхронизация графа из SQLite-хранилища.
    pub fn from_store(store: &TechStore) -> Result<Self, TechError> {
        let mut graph = Self::new();
        graph.sync_from_store(store)?;
        Ok(graph)
    }

    /// Очищает граф и заново загружает его из SQLite.
    pub fn sync_from_store(&mut self, store: &TechStore) -> Result<(), TechError> {
        self.nodes.clear();
        self.index.clear();
        self.edges.clear();
        self.outgoing.clear();
        self.incoming.clear();

        let materials = store.list_materials()?;
        let operations = store.list_operations()?;
        let routes = store.list_routes()?;
        let batches = store.list_batches()?;
        let jobs = store.list_jobs()?;

        for m in materials {
            self.insert(ModelNode::Material(m))?;
        }
        for op in operations {
            let material_id = op.material_id;
            let op_id = op.id;
            self.insert(ModelNode::Operation(op))?;
            if let Some(mid) = material_id {
                if let (Some(from), Some(to)) = (
                    self.find(NodeKind::Operation, op_id),
                    self.find(NodeKind::Material, mid),
                ) {
                    self.add_edge(from, to, EdgeKind::UsesMaterial, None);
                }
            }
        }
        for r in routes {
            let route_key = r.id;
            self.insert(ModelNode::Route(r))?;
            let from = self
                .find(NodeKind::Route, route_key)
                .ok_or_else(|| TechError::Database("маршрут не найден в графе".into()))?;
            for step in store.route_steps(route_key)? {
                if let Some(to) = self.find(NodeKind::Operation, step.operation.id) {
                    self.add_edge(from, to, EdgeKind::RouteStep, Some(step.position));
                }
            }
        }
        for b in batches {
            let route_id = b.route_id;
            let batch_id = b.id;
            self.insert(ModelNode::Batch(b))?;
            if let (Some(from), Some(to)) = (
                self.find(NodeKind::Batch, batch_id),
                self.find(NodeKind::Route, route_id),
            ) {
                self.add_edge(from, to, EdgeKind::BatchRoute, None);
            }
        }
        for j in jobs {
            let batch_id = j.batch_id;
            let route_id = j.route_id;
            let job_id = j.id;
            self.insert(ModelNode::Job(j))?;
            let from = self
                .find(NodeKind::Job, job_id)
                .ok_or_else(|| TechError::Database("джоба не найдена в графе".into()))?;
            if let Some(to) = self.find(NodeKind::Batch, batch_id) {
                self.add_edge(from, to, EdgeKind::JobBatch, None);
            }
            if let Some(to) = self.find(NodeKind::Route, route_id) {
                self.add_edge(from, to, EdgeKind::JobRoute, None);
            }
            for log in store.list_logs(job_id)? {
                let log_id = log.id;
                self.insert(ModelNode::Log(log))?;
                if let Some(to) = self.find(NodeKind::Log, log_id) {
                    self.add_edge(from, to, EdgeKind::JobLog, None);
                }
            }
            for artifact in store.list_artifacts(job_id)? {
                let artifact_id = artifact.id;
                self.insert(ModelNode::Artifact(artifact))?;
                if let Some(to) = self.find(NodeKind::Artifact, artifact_id) {
                    self.add_edge(from, to, EdgeKind::JobArtifact, None);
                }
            }
        }
        Ok(())
    }

    fn insert(&mut self, node: ModelNode) -> Result<NodeId, TechError> {
        let key = (node.kind(), node.key());
        if self.index.contains_key(&key) {
            return Err(TechError::Validation(format!(
                "Узел {:?}#{} уже существует в графе",
                key.0, key.1
            )));
        }
        let id = self.nodes.len();
        self.nodes.push(GraphNode { id, node });
        self.index.insert(key, id);
        Ok(id)
    }

    pub fn add_node(&mut self, node: ModelNode) -> Result<NodeId, TechError> {
        self.insert(node)
    }

    pub fn add_edge(
        &mut self,
        from: NodeId,
        to: NodeId,
        kind: EdgeKind,
        position: Option<i64>,
    ) -> Option<usize> {
        if from >= self.nodes.len() || to >= self.nodes.len() {
            return None;
        }
        let idx = self.edges.len();
        self.edges.push(GraphEdge {
            from,
            to,
            kind,
            position,
        });
        self.outgoing.entry(from).or_default().push(idx);
        self.incoming.entry(to).or_default().push(idx);
        Some(idx)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    pub fn node(&self, id: NodeId) -> Option<&GraphNode> {
        self.nodes.get(id)
    }

    pub fn find(&self, kind: NodeKind, key: i64) -> Option<NodeId> {
        self.index.get(&(kind, key)).copied()
    }

    pub fn node_by_key(&self, kind: NodeKind, key: i64) -> Option<&GraphNode> {
        self.find(kind, key).and_then(|id| self.node(id))
    }

    pub fn nodes_of_kind(&self, kind: NodeKind) -> Vec<&GraphNode> {
        self.nodes.iter().filter(|n| n.kind() == kind).collect()
    }

    pub fn out_edges(&self, id: NodeId, kind: Option<EdgeKind>) -> Vec<&GraphEdge> {
        self.outgoing
            .get(&id)
            .map(|list| {
                list.iter()
                    .map(|&ei| &self.edges[ei])
                    .filter(|e| kind.map_or(true, |k| e.kind == k))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn in_edges(&self, id: NodeId, kind: Option<EdgeKind>) -> Vec<&GraphEdge> {
        self.incoming
            .get(&id)
            .map(|list| {
                list.iter()
                    .map(|&ei| &self.edges[ei])
                    .filter(|e| kind.map_or(true, |k| e.kind == k))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn out_neighbors(&self, id: NodeId, kind: EdgeKind) -> Vec<NodeId> {
        self.out_edges(id, Some(kind))
            .into_iter()
            .map(|e| e.to)
            .collect()
    }

    pub fn in_neighbors(&self, id: NodeId, kind: EdgeKind) -> Vec<NodeId> {
        self.in_edges(id, Some(kind))
            .into_iter()
            .map(|e| e.from)
            .collect()
    }

    /// Обход в ширину от узла (с опциональным фильтром по типу рёбер).
    pub fn bfs(&self, start: NodeId, edge_kind: Option<EdgeKind>) -> Vec<NodeId> {
        if start >= self.nodes.len() {
            return Vec::new();
        }
        let mut visited = HashSet::new();
        let mut order = Vec::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            order.push(cur);
            for e in self.out_edges(cur, edge_kind) {
                if visited.insert(e.to) {
                    queue.push_back(e.to);
                }
            }
        }
        order
    }

    /// Шаги маршрута в порядке позиций.
    pub fn route_operations(&self, route_id: i64) -> Result<Vec<Operation>, TechError> {
        let route_node = self.find(NodeKind::Route, route_id).ok_or_else(|| {
            TechError::Validation(format!("Маршрут #{route_id} не найден в графе"))
        })?;
        let mut steps: Vec<(i64, Operation)> = self
            .out_edges(route_node, Some(EdgeKind::RouteStep))
            .into_iter()
            .filter_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Operation(op)) => {
                    Some((e.position.unwrap_or(i64::MAX), op.clone()))
                }
                _ => None,
            })
            .collect();
        steps.sort_by_key(|(pos, _)| *pos);
        Ok(steps.into_iter().map(|(_, op)| op).collect())
    }

    /// Материал, привязанный к операции (ребро UsesMaterial).
    pub fn operation_material(&self, operation_id: i64) -> Option<&Material> {
        let op_node = self.find(NodeKind::Operation, operation_id)?;
        self.out_edges(op_node, Some(EdgeKind::UsesMaterial))
            .into_iter()
            .find_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Material(m)) => Some(m),
                _ => None,
            })
    }

    pub fn batch_route(&self, batch_id: i64) -> Option<&Route> {
        let batch_node = self.find(NodeKind::Batch, batch_id)?;
        self.out_edges(batch_node, Some(EdgeKind::BatchRoute))
            .into_iter()
            .find_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Route(r)) => Some(r),
                _ => None,
            })
    }

    pub fn job_batch(&self, job_id: i64) -> Option<&Batch> {
        let job_node = self.find(NodeKind::Job, job_id)?;
        self.out_edges(job_node, Some(EdgeKind::JobBatch))
            .into_iter()
            .find_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Batch(b)) => Some(b),
                _ => None,
            })
    }

    pub fn job_logs(&self, job_id: i64) -> Vec<&JobLog> {
        let Some(job_node) = self.find(NodeKind::Job, job_id) else {
            return Vec::new();
        };
        self.out_edges(job_node, Some(EdgeKind::JobLog))
            .into_iter()
            .filter_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Log(l)) => Some(l),
                _ => None,
            })
            .collect()
    }

    pub fn job_artifacts(&self, job_id: i64) -> Vec<&Artifact> {
        let Some(job_node) = self.find(NodeKind::Job, job_id) else {
            return Vec::new();
        };
        self.out_edges(job_node, Some(EdgeKind::JobArtifact))
            .into_iter()
            .filter_map(|e| match self.node(e.to).map(|n| &n.node) {
                Some(ModelNode::Artifact(a)) => Some(a),
                _ => None,
            })
            .collect()
    }

    pub fn stats(&self) -> GraphStats {
        let count = |kind: NodeKind| self.nodes.iter().filter(|n| n.kind() == kind).count();
        let edges_of = |kind: EdgeKind| self.edges.iter().filter(|e| e.kind == kind).count();
        GraphStats {
            nodes: self.nodes.len(),
            edges: self.edges.len(),
            materials: count(NodeKind::Material),
            operations: count(NodeKind::Operation),
            routes: count(NodeKind::Route),
            batches: count(NodeKind::Batch),
            jobs: count(NodeKind::Job),
            logs: count(NodeKind::Log),
            artifacts: count(NodeKind::Artifact),
            route_steps: edges_of(EdgeKind::RouteStep),
            uses_material: edges_of(EdgeKind::UsesMaterial),
        }
    }

    pub fn summary(&self) -> String {
        self.stats().summary()
    }
}
