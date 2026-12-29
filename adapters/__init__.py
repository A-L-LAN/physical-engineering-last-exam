
"""
PLE Engineering Adapter Package

Central exports for the PLE task-solving system.

Modules:
    drawing_adapter       - Drawing and source evidence inventory
    engineering_planner   - Engineering task decomposition
    geometry_adapter      - Geometry and clearance validation
    routing_optimizer     - Obstacle-aware route generation
    ifc_adapter           - IFC file validation
    repair_adapter        - Validation failure recovery
"""

from .drawing_adapter import DrawingAdapter, DrawingEvidence, DrawingResult

from .engineering_planner import (
    EngineeringPlanner,
    EngineeringPlan,
    Stage,
    StageStatus,
    Requirement,
    RequirementType,
    EvidenceReference,
    PlanningWarning,    
)

from .geometry_adapter import (
    GeometryAdapter,
    AABB,
    Finding,
)

from .routing_optimizer import (
    RoutingOptimizer,
    Rect,
    RouteResult,
)

from .ifc_adapter import IFCAdapter

from .repair_adapter import (
    RepairAdapter,
    RepairItem,
    RepairAction,
    RepairAttempt,
    RepairReport,
    RepairConfig,
    RepairStatus,
    RepairPriority,
    RepairCategory,
    RepairError,
    RepairLimitReached,    
)

from .drawing_relationships import DrawingRelationshipAnalyzer

__version__ = "0.1.0"

__all__ = [
    # Drawing
    "DrawingAdapter",
    "DrawingEvidence",
    "DrawingResult",

    # Engineering planning
    "EngineeringPlanner",
    "EngineeringPlan",
    "Stage",
    "StageStatus",
    "Requirement",
    "RequirementType",
    "EvidenceReference",
    "PlanningWarning",    

    # Geometry
    "GeometryAdapter",
    "AABB",
    "Finding",

    # Routing
    "RoutingOptimizer",
    "Rect",
    "RouteResult",

    # IFC
    "IFCAdapter",

    # Repair
    "RepairAdapter",
    "RepairItem",
    "RepairAction",
    "RepairAttempt",
    "RepairReport",
    "RepairConfig",
    "RepairStatus",
    "RepairPriority",
    "RepairCategory",
    "RepairError",
    "RepairLimitReached",    
]
