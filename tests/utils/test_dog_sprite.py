"""The progress-bar dog sprite: frame geometry, palette coverage and half-block packing."""

import unittest

from gene_finder.utils import dog_sprite as dog


def all_frames():
    for step in list(range(dog.WALK_STEPS)) + ["stand"]:
        for wag in (False, True):
            yield dog.compose(step, wag=wag)
    for wag in (False, True):
        for blink in (False, True):
            yield dog.compose(look=True, wag=wag, blink=blink)


class DogSpriteTest(unittest.TestCase):
    def test_frames_are_w_by_h_with_known_colours(self):
        for frame in all_frames():
            self.assertEqual(len(frame), dog.H)
            for row in frame:
                self.assertEqual(len(row), dog.W)
                self.assertLessEqual(set(row) - {"."}, set(dog.PALETTE))

    def test_walk_frames_differ_and_feet_touch_the_ground(self):
        walk = [dog.compose(k) for k in range(dog.WALK_STEPS)]
        self.assertEqual(len({tuple(f) for f in walk}), dog.WALK_STEPS)
        for frame in walk:
            self.assertIn("o", frame[-1])  # at least one paw planted on the bottom row

    def test_look_shows_the_far_eye_and_blink_closes_both(self):
        side, look = dog.compose(), dog.compose(look=True)
        self.assertEqual(sum(r.count("w") for r in side), 1)
        self.assertEqual(sum(r.count("w") for r in look), 2)
        self.assertEqual(sum(r.count("w") for r in dog.compose(look=True, blink=True)), 0)

    def test_to_cells_packs_two_pixel_rows_per_line(self):
        cells = dog.to_cells(dog.compose(1))
        self.assertEqual(len(cells), dog.H // 2)
        self.assertTrue(all(len(line) == dog.W for line in cells))
        chars = {c for line in cells for c, _, _ in line}
        self.assertLessEqual(chars, {" ", "\u2580", "\u2584", "\u2588"})
        for line in cells:
            for ch, fg, bg in line:
                self.assertEqual(ch == " ", fg is None)
                if bg is not None:
                    self.assertEqual(ch, "\u2580")


if __name__ == "__main__":
    unittest.main()
