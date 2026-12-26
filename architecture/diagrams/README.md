# Диаграммы архитектуры

Каталог содержит актуальные PlantUML-диаграммы, отражающие Rust-реализацию
TSPICE Laboratory. Диаграммы не зависят от Python/PyQt/FastAPI/Django.

Рендер:

```powershell
# plantuml.jar или плагин IDE
java -jar plantuml.jar architecture/diagrams/*.puml
```

| Файл | Содержание |
|---|---|
| `01_context.puml` | системный контекст |
| `02_containers.puml` | контейнеры и крейты |
| `03_components_solver.puml` | вычислительное ядро |
| `04_components_ui.puml` | GUI |
| `05_domain_classes.puml` | доменные классы |
| `06_data_sqlite.puml` | SQLite-схема |
| `07_data_lattice_parquet.puml` | решётка/Parquet/дефекты |
| `08_algorithm_fem.puml` | A-1 FEM |
| `09_algorithm_quantum_poisson.puml` | A-2 Quantum-Poisson |
| `10_algorithm_reduced_pde.puml` | A-3 reduced PDE |
| `11_algorithm_memory_state.puml` | A-4 state-ODE памяти |
| `12_algorithm_extraction_verification.puml` | A-5/A-6/S10 |
| `13_algorithm_neural_unet.puml` | A-7 U-Net |
| `14_algorithm_gnn.puml` | A-8 GNN/PINN |
| `15_algorithm_hybrid_runtime.puml` | A-9/A-10 |
| `16_tech_process_flow.puml` | технологический маршрут |
| `17_deployment.puml` | сборка/CI/CD |
| `18_ui_tabs.puml` | вкладки UI |

Обзорная документация: [`../ARCHITECTURE.md`](../ARCHITECTURE.md),
[`../ENTERPRISE_ARCHITECTURE.md`](../ENTERPRISE_ARCHITECTURE.md).
