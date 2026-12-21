# -*- coding: utf-8 -*-
"""Per-page visual diff against the slidep reference renders."""
import os
import sys
from PIL import Image, ImageChops

sys.path.insert(0, os.getcwd())
import paths

REF = os.path.join(os.getcwd(), 'ref')
SHOT = paths.SHOT
N = len([f for f in os.listdir(REF) if f.endswith('.png')]) if os.path.isdir(REF) else 0


def main():
    tot = []
    for i in range(1, N + 1):
        a = Image.open(os.path.join(REF, 'p%02d.png' % i)).convert('RGB')
        b = Image.open(os.path.join(SHOT, 'p%02d.png' % i)).convert('RGB')
        if a.size != b.size:
            b = b.resize(a.size)
        h = ImageChops.difference(a, b).convert('L').histogram()
        tot.append((i, sum(h[18:]) * 100.0 / (a.size[0] * a.size[1])))
    print(' '.join('p%02d:%.1f' % t for t in tot))
    print('mean %.2f' % (sum(x[1] for x in tot) / len(tot)))
    worst = sorted(tot, key=lambda x: -x[1])[:6]
    print('worst', ' '.join('p%02d:%.1f' % t for t in worst))


if __name__ == '__main__':
    main()
