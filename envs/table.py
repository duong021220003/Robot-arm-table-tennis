
import numpy as np
import pybullet as p
from typing import Tuple


# ── ITTF constants ────────────────────────────────────────────────────────────
TABLE_LENGTH    = 2.740     # m  (full length)
TABLE_WIDTH     = 1.525     # m
TABLE_THICKNESS = 0.030     # m  (slab thickness)
TABLE_HEIGHT    = 0.38     # m  (top surface above floor)

NET_HEIGHT      = 0.001    # m  above table surface
NET_THICKNESS   = 0.010     # m

# shift table centre in x so robot (at origin) is at one end
TABLE_OFFSET_X  = 1.37     # m  → table x ∈ [-0.57, 2.17]
TABLE_OFFSET_Y  = 0      # m

# surface z (floor = 0)
SURFACE_Z = TABLE_HEIGHT + TABLE_THICKNESS / 2   # centre of slab
TABLE_TOP_Z = TABLE_HEIGHT                        # actual top face

# colours
BLUE  = [0.10, 0.30, 0.80, 1.0]
WHITE = [0.95, 0.95, 0.95, 1.0]
GRAY  = [0.35, 0.35, 0.35, 1.0]
GREEN = [0.15, 0.55, 0.15, 1.0]     # legs


class Table:
    """
    ITTF table-tennis table: playing surface + net + four legs.

    Parameters
    ----------
    physics_client : int
        PyBullet client ID.
    offset_x : float
        Shift the table centre along x [m] (default TABLE_OFFSET_X).
    offset_y : float
        Shift the table centre along y [m] (default TABLE_OFFSET_Y).
    """

    def __init__(
        self,
        physics_client: int,
        offset_x: float = TABLE_OFFSET_X,
        offset_y: float = TABLE_OFFSET_Y,
    ):
        self._client   = physics_client
        self._ox       = offset_x
        self._oy       = offset_y
        self._body_ids = []

        self._build()

    # ══════════════════════════════════════════════════════════════════════════
    # Construction
    # ══════════════════════════════════════════════════════════════════════════

    def _box(
        self,
        half_extents: Tuple[float, float, float],
        pos: Tuple[float, float, float],
        rgba,
        mass: float = 0.0,
        restitution: float = 0.85,
        lateral_friction: float = 0.6,
    ) -> int:
        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self._client,
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
            physicsClientId=self._client,
        )
        body = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            physicsClientId=self._client,
        )
        p.changeDynamics(
            body, -1,
            restitution=restitution,
            lateralFriction=lateral_friction,
            physicsClientId=self._client,
        )
        self._body_ids.append(body)
        return body

    def _build(self):
        ox, oy = self._ox, self._oy

        # ── playing surface ───────────────────────────────────────────────────
        self._table_id = self._box(
            half_extents=(TABLE_LENGTH / 2, TABLE_WIDTH / 2, TABLE_THICKNESS / 2),
            pos=(ox, oy, TABLE_HEIGHT - TABLE_THICKNESS / 2),
            rgba=BLUE,
            restitution=0.85,
            lateral_friction=0.6,
        )

        # ── centre line (visual only, mass=0, no collision) ───────────────────
        self._box(
            half_extents=(TABLE_LENGTH / 2, 0.010, 0.001),
            pos=(ox, oy, TABLE_HEIGHT + 0.001),
            rgba=WHITE,
            mass=0.0,
        )

        # ── end lines ─────────────────────────────────────────────────────────
        for sign in (-1, 1):
            self._box(
                half_extents=(0.010, TABLE_WIDTH / 2, 0.001),
                pos=(ox + sign * TABLE_LENGTH / 2, oy, TABLE_HEIGHT + 0.001),
                rgba=WHITE,
                mass=0.0,
            )

        # ── side lines ────────────────────────────────────────────────────────
        for sign in (-1, 1):
            self._box(
                half_extents=(TABLE_LENGTH / 2, 0.010, 0.001),
                pos=(ox, oy + sign * TABLE_WIDTH / 2, TABLE_HEIGHT + 0.001),
                rgba=WHITE,
                mass=0.0,
            )

        # ── net post left ─────────────────────────────────────────────────────
        post_h = NET_HEIGHT + 0.010
        for sign in (-1, 1):
            self._box(
                half_extents=(0.008, 0.008, post_h / 2),
                pos=(ox, oy + sign * (TABLE_WIDTH / 2 + 0.015),
                     TABLE_HEIGHT + post_h / 2),
                rgba=GRAY,
            )

        # ── net (thin box, allows ball to interact) ───────────────────────────
        self._net_id = self._box(
            half_extents=(NET_THICKNESS / 2, TABLE_WIDTH / 2, NET_HEIGHT / 2),
            pos=(ox, oy, TABLE_HEIGHT + NET_HEIGHT / 2),
            rgba=WHITE,
            restitution=0.2,
            lateral_friction=0.8,
        )

        # ── legs ──────────────────────────────────────────────────────────────
        leg_h  = 0.35
        leg_hw = 0.04
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx = ox + sx * (TABLE_LENGTH / 2 - 0.10)
                ly = oy + sy * (TABLE_WIDTH  / 2 - 0.08)
                self._box(
                    half_extents=(leg_hw, leg_hw, leg_h / 2),
                    pos=(lx, ly, leg_h / 2),
                    rgba=GREEN,
                )

    # ══════════════════════════════════════════════════════════════════════════
    # Geometry helpers (used by workspace checker, reward, etc.)
    # ══════════════════════════════════════════════════════════════════════════

    @property
    def surface_z(self) -> float:
        """Z coordinate of the table top surface [m]."""
        return TABLE_HEIGHT

    @property
    def x_min(self) -> float:
        return self._ox - TABLE_LENGTH / 2

    @property
    def x_max(self) -> float:
        return self._ox + TABLE_LENGTH / 2

    @property
    def y_min(self) -> float:
        return self._oy - TABLE_WIDTH / 2

    @property
    def y_max(self) -> float:
        return self._oy + TABLE_WIDTH / 2

    @property
    def net_x(self) -> float:
        """X position of the net centre."""
        return self._ox

    @property
    def robot_half_x_range(self) -> Tuple[float, float]:
        """X range of the robot's half of the table."""
        return (self.x_min, self._ox)

    @property
    def opponent_half_x_range(self) -> Tuple[float, float]:
        """X range of the opponent's half of the table."""
        return (self._ox, self.x_max)

    def is_on_surface(self, pos, margin: float = 0.02) -> bool:
        """
        Return True if pos is above the table surface (within margin of z).
        """
        pos = np.array(pos)
        on_x = self.x_min <= pos[0] <= self.x_max
        on_y = self.y_min <= pos[1] <= self.y_max
        on_z = abs(pos[2] - TABLE_HEIGHT) < margin
        return bool(on_x and on_y and on_z)

    def is_over_table(self, pos) -> bool:
        """Return True if pos is directly above the table (any height)."""
        pos = np.array(pos)
        return bool(
            self.x_min <= pos[0] <= self.x_max and
            self.y_min <= pos[1] <= self.y_max and
            pos[2] >= TABLE_HEIGHT
        )

    @property
    def body_ids(self):
        return list(self._body_ids)

    @property
    def table_id(self) -> int:
        return self._table_id

    @property
    def net_id(self) -> int:
        return self._net_id