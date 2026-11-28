"""Plot measured corpus CER by manuscript from the aggregate results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


LABELS = {'heidelberg': 'TrOCR Large · Heidelberg', 'old_nepali': 'TrOCR Large · research', 'old_base': 'TrOCR Base · Old Nepali',
          'midf_head': 'Sanskrit PP-OCRv6 · adapted', 'midf': 'Sanskrit PP-OCRv6',
          'crnn': 'MANTRA CRNN–CTC', 'flame': 'FLAME · Sanskrit CRNN', 'htrvt': 'HTR-VT · LAM transfer',
          'paddle_dev': 'Devanagari PP-OCRv5', 'paddle_vl': 'PaddleOCR-VL-1.5', 'tesseract': 'Tesseract · Nepali',
          'sano': 'sanoOCR · Nepali line reader'}
COLUMNS = [('val', 'PD_0002_0001', 'Kirtipur\n16 lines'), ('test', 'LD_0001_0001', 'Royal grant\n14 lines'),
           ('test', 'Tsum_0001_0010', 'Summons\n7 lines'), ('test', 'Tsum_0001_0009', 'Receipt\n2 lines'),
           ('sanskrit', 'FLAME', 'Sanskrit\n19 lines')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    scores = json.loads(args.results.read_text(encoding='utf-8'))
    order = sorted(scores, key=lambda m: scores[m]['val']['all']['cer'])
    values = np.array([[100 * scores[m][split]['documents'][doc]['cer'] for split,doc,_ in COLUMNS] for m in order])
    colors = LinearSegmentedColormap.from_list('document_cer', ['#eff8f6', '#a6cec8', '#397778', '#163944'])
    norm = Normalize(0, 100, clip=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(9.8, 0.44 * len(order) + 1.95))
    fig.subplots_adjust(left=.32, right=.985, top=.78, bottom=.12)
    fig.text(.025, .946, 'Character error rate by manuscript', fontsize=17, weight='bold', color='#172e35')
    fig.text(.025, .89, 'Lower values indicate fewer transcription edits per 100 reference characters.', fontsize=10)
    ax.imshow(values, cmap=colors, norm=norm, aspect='auto')
    ax.set_xticks(range(len(COLUMNS)), [c[2] for c in COLUMNS])
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order])
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=6)
    for i in range(len(order)):
        for j in range(len(COLUMNS)):
            value = values[i, j]
            color = 'white' if value > 61 else '#112d31'
            ax.text(j, i, f'{value:.1f}%', ha='center', va='center', color=color, fontsize=10)
    for edge in (0.5, 3.5):
        ax.axvline(edge, color='white', lw=3.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.025, .04, 'Kirtipur is the validation manuscript. The final column is an external transfer check. Colour saturates at 100%.', fontsize=9)
    fig.savefig(args.output, dpi=170, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
