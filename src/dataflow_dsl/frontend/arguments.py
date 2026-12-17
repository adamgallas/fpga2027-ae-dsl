"""Public argument categories, independent of hardware namespaces."""
from ..ir.expr import Expr
from ..ir.nodes import Value
from .resources import ResourceArray, ResourceGroup, ResourceRef, ResourceSpec


type IndexArg = int | Expr | Value
type ScalarArg = int | float | Expr
type Shape = tuple[IndexArg, ...]
type DramResource = ResourceRef | ResourceSpec
type ResourceTree = ResourceGroup | ResourceArray | ResourceRef | ResourceSpec
