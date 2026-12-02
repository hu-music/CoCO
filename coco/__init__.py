"""New, explicit implementation of the CoCO/ISMO optimization design."""

from coco.ismo.targets import Targets
from coco.ismo.optimizer import Config, optimize
from coco.sections import SectionPlan, optimize_sections

__all__ = ["Targets", "Config", "optimize", "SectionPlan", "optimize_sections"]
