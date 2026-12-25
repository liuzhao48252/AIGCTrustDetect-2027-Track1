from data import *
from grams import matrix,LENS
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier as Hist
from sklearn.metrics import f1_score,confusion_matrix
from threadpoolctl import threadpool_limits

def tree():
    return Hist(max_iter=185,max_leaf_nodes=24,l2_regularization=1.,early_stopping=False,random_state=42)

def metrics(y,p):
    labels=np.argmax(p,1)
    f=f1_score(y,labels,average=None,labels=[0,1,2])
    return dict(macro=float(f.mean()),f1=f.tolist(),cm=confusion_matrix(y,labels,labels=[0,1,2]).tolist())
