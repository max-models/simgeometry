"""Package exports for geometric object definitions."""

# 1D objects
# 2D objects
from simgeometry.objects.aperture2d import Aperture2D
from simgeometry.objects.aperture3d import Aperture3D
from simgeometry.objects.circle import Circle
from simgeometry.objects.cone import Cone
from simgeometry.objects.cuboid import Cuboid
from simgeometry.objects.cylinder import Cylinder
from simgeometry.objects.emitter_tip import EmitterTip, EmitterTip2D
from simgeometry.objects.fourier_surface import FourierSurface
from simgeometry.objects.function_object import FunctionObject2D, FunctionObject3D
from simgeometry.objects.helix import Helix
from simgeometry.objects.implicit import ImplicitShape, MembershipShape
from simgeometry.objects.line import Line
from simgeometry.objects.polygon import Polygon
from simgeometry.objects.polyline import Polyline
from simgeometry.objects.rectangle import Rectangle
from simgeometry.objects.revolved_polygon import RevolvedPolygon
from simgeometry.objects.slanted_tube import SlantedTube

# 3D objects
from simgeometry.objects.sphere import Sphere
from simgeometry.objects.torus import Torus
from simgeometry.objects.triangle import Triangle
from simgeometry.objects.triangle_mesh import SurfaceHits, TriangleMesh
from simgeometry.objects.tube import Tube

__all__ = [
    # 2D objects
    "Aperture2D",
    "Aperture3D",
    "Circle",
    "Cone",
    "Cuboid",
    "Cylinder",
    "EmitterTip",
    "EmitterTip2D",
    "FourierSurface",
    "FunctionObject2D",
    "FunctionObject3D",
    "Helix",
    "ImplicitShape",
    "Line",
    "MembershipShape",
    "Polygon",
    "Polyline",
    "Rectangle",
    "RevolvedPolygon",
    "SlantedTube",
    # 3D objects
    "Sphere",
    "Torus",
    "SurfaceHits",
    "Triangle",
    "TriangleMesh",
    "Tube",
]
