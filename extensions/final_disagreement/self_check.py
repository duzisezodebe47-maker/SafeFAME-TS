"""Small functional checks; these synthetic arrays are NOT experiment results."""
import numpy as np
from analyze import CANDIDATES, EVALUATED, decision_threshold, disagreement, group_metrics, losses, retention_curves

p = {name: np.full((4, 2), value, dtype=float) for name,value in zip(CANDIDATES, (0, 3, 6))}
np.testing.assert_allclose(disagreement(p, 2), np.sqrt(6)*2)
np.testing.assert_allclose(decision_threshold(p, 2), np.sqrt(6)*2)
p.update(SelectedNumeric=np.zeros((4, 2)), DirectFusion=np.ones((4, 2)))
y = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
loss = losses(y, p)
groups = group_metrics(4, np.array([False,False,True,True]), np.array([False,True,False,True]), loss)
assert len(groups) == 18
empty = group_metrics(4, np.zeros(4,dtype=bool), np.zeros(4,dtype=bool), loss)
assert any(r['origins'] == 0 and r['mse'] == '' for r in empty)
curves = retention_curves(4, np.array([4,3,2,1]), np.array([1,2,3,4]), np.arange(4), loss, 100, 2026)
assert curves == retention_curves(4, np.array([4,3,2,1]), np.array([1,2,3,4]), np.arange(4), loss, 100, 2026)
assert next(r['mse'] for r in curves if r['method']=='disagreement' and r['model']=='SelectedNumeric' and r['retained']==1) == 9
assert next(r['mse'] for r in curves if r['method']=='volatility13' and r['model']=='SelectedNumeric' and r['retained']==1) == 0
for row in curves:
    if row['retained'] == 4:
        for metric in ('mse','mae'):
            np.testing.assert_allclose(row[metric], loss[row['model']][metric].mean())
assert np.quantile([1,2,3,4], .75, method='linear') == 3.25
print('PASS: population SD and scale, group reconstruction, empty groups, seeded nested random retention, full coverage')
