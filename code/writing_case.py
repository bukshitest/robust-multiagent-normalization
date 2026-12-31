"""Section 6.1: student writing rated by 43 raters (CRAN package immer, data.immer04a)."""
import os
from pathlib import Path

import numpy as np

CRITERIA = ['TA', 'CC', 'GR', 'VOC']
DATA = os.environ.get('PANEL_DATA', str(Path(__file__).resolve().parent / 'panel_data'))


def texts(task):
    """Ratings Y[rater, text, criterion] of the texts of one task that every rater assessed, and their ids."""
    import pyreadr
    d = pyreadr.read_r(DATA + '/immer/data/data.immer04a.rda')['data.immer04a']
    d = d[d.task == task]
    count = d.groupby('idstud').rater.nunique()
    d = d[d.idstud.isin(count[count == d.rater.nunique()].index)]
    wide = d.pivot(index='rater', columns='idstud', values=CRITERIA)
    Y = wide.to_numpy(float).reshape(len(wide), len(CRITERIA), -1).transpose(0, 2, 1)
    assert not np.isnan(Y).any()
    return Y, [int(i) for i in wide['TA'].columns]
