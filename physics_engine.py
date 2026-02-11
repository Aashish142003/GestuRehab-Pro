import pymunk
from pymunk import Vec2d
import math

class TargetZone:
    def __init__(self, x, y, width, height, zone_id):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.zone_id = zone_id
        self.active_bodies = set()

class ZeroGPhysics:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.objects = []
        self.target_zones = []
        self.reps = 0
        self.last_capture_time = 0
        
        # Create boundaries
        self._create_boundaries()
        
    def _create_boundaries(self):
        static_body = self.space.static_body
        lines = [
            pymunk.Segment(static_body, (0, 0), (self.width, 0), 5), # Bottom
            pymunk.Segment(static_body, (0, 0), (0, self.height), 5), # Left
            pymunk.Segment(static_body, (self.width, 0), (self.width, self.height), 5), # Right
            pymunk.Segment(static_body, (0, self.height), (self.width, self.height), 5), # Top
        ]
        for line in lines:
            line.elasticity = 0.9
            line.friction = 0.5
            self.space.add(line)

    def add_object(self, x, y, width=100, height=60, mass=1):
        moment = pymunk.moment_for_box(mass, (width, height))
        body = pymunk.Body(mass, moment)
        body.position = x, y
        shape = pymunk.Poly.create_box(body, (width, height))
        shape.elasticity = 0.9
        shape.friction = 0.5
        self.space.add(body, shape)
        self.objects.append(body)
        return body

    def add_target_zone(self, x, y, width=150, height=100, zone_id="target_1"):
        zone = TargetZone(x, y, width, height, zone_id)
        self.target_zones.append(zone)
        return zone

    def update(self, dt):
        self.space.step(dt)
        # Boundary constraints - bounce
        for body in self.objects:
            pos = body.position
            if pos.y > self.height:
                body.position = Vec2d(pos.x, self.height)
                body.velocity = Vec2d(body.velocity.x, -1 * abs(body.velocity.y) * 0.5)
            elif pos.y < 0:
                body.position = Vec2d(pos.x, 0)
                body.velocity = Vec2d(body.velocity.x, abs(body.velocity.y) * 0.5)
            
            if pos.x > self.width:
                body.position = Vec2d(self.width, pos.y)
                body.velocity = Vec2d(-1 * abs(body.velocity.x) * 0.5, body.velocity.y)
            elif pos.x < 0:
                body.position = Vec2d(0, pos.y)
                body.velocity = Vec2d(abs(body.velocity.x) * 0.5, body.velocity.y)
        
        # Target Zone logic
        for zone in self.target_zones:
            new_active = set()
            for body in self.objects:
                bx, by = body.position
                if (zone.x <= bx <= zone.x + zone.width and 
                    zone.y <= by <= zone.y + zone.height):
                    new_active.add(id(body))
                    if id(body) not in zone.active_bodies:
                        self.reps += 1 # New entry detected
            zone.active_bodies = new_active

    def apply_impulse(self, body, impulse_vec):
        body.apply_impulse_at_local_point(impulse_vec)

    def get_object_states(self):
        states = []
        for body in self.objects:
            shape = list(body.shapes)[0]
            if isinstance(shape, pymunk.Poly):
                vertices = []
                poly_shape: pymunk.Poly = shape
                for v in poly_shape.get_vertices():
                    # Transform vertices to world coordinates
                    world_v = v.rotated(body.angle) + body.position
                    vertices.append((world_v.x, world_v.y))
                states.append({
                    'id': id(body),
                    'type': 'poly',
                    'vertices': vertices,
                    'position': (body.position.x, body.position.y),
                    'angle': body.angle
                })
        return states
