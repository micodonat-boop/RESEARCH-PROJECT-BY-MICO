import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from flask import Flask,flash,redirect,render_template,request,send_from_directory,url_for
from lime.lime_tabular import LimeTabularExplainer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

BASE=Path(__file__).resolve().parent; DATA=BASE/'data'; MODELS=BASE/'models'; PLOTS=BASE/'static'/'plots'
DEMO=DATA/'sample_unsw_nb15_iot_ids.csv'; ACTIVE=DATA/'active_dataset.csv'; BUNDLE=MODELS/'xai_ids_bundle.joblib'; META=MODELS/'metrics.json'
FEATURES=['dur','sbytes','dbytes','sttl','dttl','sload','dload','spkts','dpkts','smean','dmean','ct_state_ttl','ct_srv_src','ct_dst_ltm','ct_src_dport_ltm','ct_dst_sport_ltm']
THRESH=.70
MODELS.mkdir(exist_ok=True);PLOTS.mkdir(parents=True,exist_ok=True)
app=Flask(__name__);app.secret_key='xai-ids-demo'

def clean(df):
    miss=[c for c in FEATURES+['label'] if c not in df.columns]
    if miss: raise ValueError('Missing columns: '+', '.join(miss))
    out=df[FEATURES+['label']].copy()
    for c in FEATURES: out[c]=pd.to_numeric(out[c],errors='coerce')
    out=out.replace([np.inf,-np.inf],np.nan).drop_duplicates()
    for c in FEATURES: out[c]=out[c].fillna(out[c].median() if not pd.isna(out[c].median()) else 0)
    out['label']=out['label'].apply(lambda v:0 if str(v).strip().upper() in {'0','BENIGN','NORMAL'} else 1)
    return out

def load_data():
    p=ACTIVE if ACTIVE.exists() else DEMO
    return p,clean(pd.read_csv(p))

def score(y,p): return {'accuracy':round(accuracy_score(y,p)*100,2),'precision':round(precision_score(y,p,zero_division=0)*100,2),'recall':round(recall_score(y,p,zero_division=0)*100,2),'f1':round(f1_score(y,p,zero_division=0)*100,2)}
def info():
    try:return json.loads(META.read_text())
    except:return None

def train_all():
    p,df=load_data();X=df[FEATURES];y=df['label'];Xt,Xs,yt,ys=train_test_split(X,y,test_size=.30,random_state=42,stratify=y)
    tree=DecisionTreeClassifier(max_depth=9,min_samples_leaf=5,class_weight='balanced',random_state=42);tree.fit(Xt,yt)
    log=Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42))]);log.fit(Xt,yt)
    tm=score(ys,tree.predict(Xs));lm=score(ys,log.predict(Xs));primary='Decision Tree' if tm['f1']>=lm['f1'] else 'Logistic Regression'
    ex=shap.TreeExplainer(tree);sv=ex.shap_values(Xs.iloc[:min(250,len(Xs))])
    if isinstance(sv,list): vals=sv[1] if len(sv)>1 else sv[0]
    else:
        vals=sv
        if getattr(vals,'ndim',2)==3: vals=vals[:,:,1]
    imp=np.mean(np.abs(vals),axis=0);order=np.argsort(imp)[::-1][:10]
    plt.figure(figsize=(8,5));plt.barh([FEATURES[i] for i in order][::-1],[float(imp[i]) for i in order][::-1]);plt.xlabel('Mean absolute SHAP value');plt.title('Global SHAP Feature Importance');plt.tight_layout();plt.savefig(PLOTS/'shap_global.png',dpi=150);plt.close()
    joblib.dump({'tree':tree,'log':log,'primary':primary,'train':Xt.to_numpy(),'threshold':THRESH},BUNDLE)
    meta={'dataset':p.name,'rows':len(df),'decision_tree':tm,'logistic_regression':lm,'primary_model':primary,'shap_top_features':[{'feature':FEATURES[i],'importance':round(float(imp[i]),6)} for i in np.argsort(imp)[::-1][:10]],'uncertainty_threshold':THRESH}
    META.write_text(json.dumps(meta,indent=2));return meta

def predict_one(row):
    if not BUNDLE.exists(): raise ValueError('Train models first.')
    b=joblib.load(BUNDLE);m=b['tree'] if b['primary']=='Decision Tree' else b['log'];pa=float(m.predict_proba(row)[0][1]);pb=1-pa;lab='ATTACK' if pa>=.5 else 'BENIGN';conf=max(pa,pb);trigger=lab=='ATTACK' or conf<b['threshold'];lime=[]
    if trigger:
        ex=LimeTabularExplainer(np.asarray(b['train'],dtype=float),feature_names=FEATURES,class_names=['BENIGN','ATTACK'],mode='classification',discretize_continuous=True,random_state=42)
        e=ex.explain_instance(row.iloc[0].to_numpy(float),m.predict_proba,num_features=8,top_labels=1);lbl=e.available_labels()[0];lime=[{'rule':r,'weight':round(float(w),5)} for r,w in e.as_list(label=lbl)]
    return {'label':lab,'confidence':round(conf*100,2),'attack_probability':round(pa*100,2),'benign_probability':round(pb*100,2),'lime_triggered':trigger,'lime_reason':'Suspicious prediction' if lab=='ATTACK' else ('Low confidence' if trigger else 'High-confidence benign traffic'),'lime_explanation':lime,'primary_model':b['primary']}

@app.route('/')
def home():
    p,d=load_data();c=d['label'].value_counts().to_dict();return render_template('dashboard.html',dataset_name=p.name,rows=len(d),benign=c.get(0,0),attack=c.get(1,0),info=info())
@app.route('/data',methods=['GET','POST'])
def data_page():
    if request.method=='POST':
        if request.form.get('mode')=='demo':
            if ACTIVE.exists():ACTIVE.unlink();flash('Demo dataset activated.','success');return redirect(url_for('data_page'))
        f=request.files.get('dataset_file')
        try:
            d=pd.read_csv(f);clean(d);d.to_csv(ACTIVE,index=False);flash('Dataset uploaded.','success')
        except Exception as e:flash('Dataset rejected: '+str(e),'danger')
        return redirect(url_for('data_page'))
    p,d=load_data();c=d['label'].value_counts().to_dict();return render_template('data.html',dataset_name=p.name,rows=len(d),benign=c.get(0,0),attack=c.get(1,0),preview=d.head(10).to_dict('records'),columns=FEATURES+['label'])
@app.route('/train',methods=['GET','POST'])
def train_page():
    if request.method=='POST':
        try:train_all();flash('Training completed. SHAP generated.','success')
        except Exception as e:flash('Training failed: '+str(e),'danger')
        return redirect(url_for('train_page'))
    return render_template('train.html',info=info(),model_exists=BUNDLE.exists())
@app.route('/inspect',methods=['GET','POST'])
def inspect_page():
    result=None;vals=None
    if request.method=='POST':
        try:
            if request.form.get('mode')=='csv':
                f=request.files.get('flow_file');d=pd.read_csv(f);row=d.iloc[[0]][FEATURES].copy()
                for c in FEATURES:row[c]=pd.to_numeric(row[c],errors='coerce')
                row=row.replace([np.inf,-np.inf],np.nan).fillna(0);vals=row.iloc[0].to_dict()
            else:
                vals={c:float(request.form.get(c)) for c in FEATURES};row=pd.DataFrame([vals],columns=FEATURES)
            result=predict_one(row)
        except Exception as e:flash('Inspection failed: '+str(e),'danger')
    return render_template('inspect.html',result=result,features=FEATURES,input_values=vals,model_exists=BUNDLE.exists(),info=info())
@app.route('/download/<filename>')
def download(filename):
    if filename not in {'sample_unsw_nb15_iot_ids.csv','sample_benign_flows.csv','sample_attack_flows.csv'}:return 'Not found',404
    return send_from_directory(DATA,filename,as_attachment=True)
if __name__=='__main__':
    print('Open http://127.0.0.1:5000');app.run(host='127.0.0.1',port=5000,debug=False)
