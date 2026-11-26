"""Reusable probes for the detector lessons (05, 06, 07).

LabelTracks: per object  "<class> #<track id> 0.87"  coloured by identity,
             per frame   a HUD with counts per class.
It is the lesson-04 probe without the trails — read that one first.
"""

from collections import Counter

from pyservicemaker import BatchMetadataOperator

from .draw import Overlay, set_label, style_box
from .labels import name_of

UNTRACKED = 0xFFFFFFFFFFFFFFFF


class LabelTracks(BatchMetadataOperator):
    def __init__(self, labels, title: str = ""):
        super().__init__()
        self.labels = labels
        self.title = title

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            counts, untracked = Counter(), 0
            for obj in frame.object_items:
                name = name_of(self.labels, obj.class_id)
                counts[name] += 1
                if obj.object_id == UNTRACKED:
                    untracked += 1
                    style_box(obj, obj.class_id)
                    set_label(obj, f"{name} {obj.confidence:.2f}", obj.class_id)
                else:
                    style_box(obj, obj.object_id)
                    set_label(obj, f"{name} #{obj.object_id} {obj.confidence:.2f}", obj.object_id)

            top = ", ".join(f"{k} {v}" for k, v in counts.most_common(4)) or "nothing"
            ov = Overlay(batch_meta, frame)
            ov.text(f"{self.title} [src {frame.source_id}]  {top}", 16, 16, size=20)
            if untracked and untracked == sum(counts.values()):
                ov.text("no track IDs -> see lesson 04 'bInferDone'", 16, 50, size=16,
                        bg=(0.6, 0.0, 0.0, 0.7))
            ov.commit()
