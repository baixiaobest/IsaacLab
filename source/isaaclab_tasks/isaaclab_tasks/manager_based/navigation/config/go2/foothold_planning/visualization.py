import torch
import isaaclab.sim as sim
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


class Display:
    def __init__(self):
        colors = [
            (1.0, 0.3, 0.1),
            (0.1, 0.6, 1.0),
            (0.9, 0.2, 0.9),
            (1.0, 0.9, 0.2),
            (1.0, 1.0, 1.0),
            (0.1, 1.0, 0.1),
            (1.0, 0.0, 0.0),
            (0.2, 1.0, 1.0),
        ]
        self.markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/Footholds",
                markers={
                    f"point{i}": sim.SphereCfg(
                        radius=0.026 if i < 4 else 0.013, visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)
                    )
                    for i, color in enumerate(colors)
                },
            )
        )

    def draw(self, env, pos):
        c = env.cmd
        point = env.marker_point
        valid = env.marker_kind > 0
        path = env.robot.data.root_pos_w[:, None].repeat(1, 4, 1)
        path[:, :, :2] += c.direction[:, None] * torch.linspace(0.3, 0.6, 4, device=env.device)[None, :, None]
        idx = c.legs.expand_as(c.index)
        self.markers.visualize(
            torch.cat([c.target.flatten(0, 1), pos.flatten(0, 1), point[valid], path.flatten(0, 1)]),
            marker_indices=torch.cat(
                [
                    idx.flatten(),
                    torch.full_like(idx, 4).flatten(),
                    env.marker_kind[valid],
                    torch.full_like(idx, 7).flatten(),
                ]
            ),
        )
