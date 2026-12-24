from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT / "preprocessed_dataset_1"
OUT=ROOT / "standardized"
OUT.mkdir(exist_ok=True)

def read(name, sep=None):
    path=SRC/name
    if sep is not None: return pd.read_csv(path, sep=sep)
    return pd.read_csv(path, sep=None, engine="python")

def validate_standardized_dataset(df, name):
    assert len(df)>0, f"[{name}] empty"
    assert df.columns[0]=="sex" and df.columns[-1]=="outcome", f"[{name}] invalid column order"
    assert not df.isna().any().any(), f"[{name}] missing values"
    for c in df: assert pd.api.types.is_numeric_dtype(df[c]), f"[{name}] nonnumeric {c}: {df[c].dtype}"
    assert set(df.sex.unique())=={0,1}, f"[{name}] invalid sex values {set(df.sex.unique())}"
    assert set(df.outcome.unique())=={0,1}, f"[{name}] invalid outcome values {set(df.outcome.unique())}"
    assert 0<df.sex.mean()<1 and 0<df.outcome.mean()<1, f"[{name}] degenerate class"

def finish(df, name, outfile, drops=()):
    df=df.drop(columns=[c for c in drops if c in df], errors="ignore")
    df=df.rename(columns={next((c for c in df if c.lower() in ("gender","sex")), ""):"sex"})
    feature=[c for c in df if c not in ("sex","outcome")]
    df=df[["sex"]+feature+["outcome"]]
    for c in df:
        if df[c].dtype==object:
            vals=df[c].astype(str).str.strip()
            cats=sorted(vals.unique())
            df[c]=vals.replace({v:i for i,v in enumerate(cats)})
        df[c]=pd.to_numeric(df[c], errors="raise")
    df=df.astype("int64")
    validate_standardized_dataset(df,name)
    df.to_csv(OUT/outfile,index=False)
    return {"dataset":name,"n_rows":len(df),"n_total_cols":len(df.columns),"n_features":len(df.columns)-2,"male_count":int((df.sex==1).sum()),"female_count":int((df.sex==0).sum()),"positive_count":int((df.outcome==1).sum()),"negative_count":int((df.outcome==0).sum()),"missing_values_remaining":int(df.isna().sum().sum())}

def main():
    reports=[]
    d=read("alzheimers_disease_data.csv").drop(columns=["PatientID","DoctorInCharge"]); d["Gender"]=d.Gender.replace({0:1,1:0}); d=d.rename(columns={"Gender":"sex","Diagnosis":"outcome"}); reports.append(finish(d,"Alzheimer\'s","alzheimers.csv"))
    d=read("data_arrhythmia.csv", ";"); d["sex"]=d.sex.replace({0:1,1:0}); d["diagnosis"]=d.diagnosis.replace({1:0,**{i:1 for i in range(2,17)}}); d=d.rename(columns={"diagnosis":"outcome"}); d=d.dropna(axis=1,how="all").fillna(d.median(numeric_only=True)); reports.append(finish(d,"Arrhythmia","arrhythmia.csv"))
    d=read("autism_screening.csv").drop(columns=["age_desc"]); d["gender"]=d.gender.replace({"m":1,"f":0}); d["Class/ASD"]=d["Class/ASD"].replace({"NO":0,"YES":1});
    for c in ["jundice","austim","used_app_before"]: d[c]=d[c].astype(str).str.strip().str.lower().replace({"no":0,"yes":1})
    for c in ["ethnicity","contry_of_res","relation"]:
        d[c]=d[c].fillna("Unknown").astype(str).str.strip().replace({"others":"Others", "\'South Asian\'":"South Asian"}); d[c]=d[c].replace({v:i for i,v in enumerate(sorted(d[c].unique()))})
    d=d.rename(columns={"gender":"sex","Class/ASD":"outcome"}); reports.append(finish(d,"Autism","autism.csv"))
    d=read("finalalldata.csv").drop(columns=["uid"]); d["sex"]=d.sex.replace({1:1,2:0}); d=d.rename(columns={"label":"outcome"}); reports.append(finish(d,"COPD","copd.csv",drops=("location",)))
    d=read("diabetes_data_upload.csv").rename(columns={"Gender":"sex","class":"outcome"}); d.sex=d.sex.replace({"Male":1,"Female":0}); d.outcome=d.outcome.replace({"Negative":0,"Positive":1});
    for c in d.columns.difference(["Age","sex","outcome"]): d[c]=d[c].replace({"No":0,"Yes":1})
    reports.append(finish(d,"Diabetes","diabetes.csv"))
    d=read("healthcare-dataset-stroke-data.csv"); d=d[d.gender!="Other"].drop(columns=["id"]); d.gender=d.gender.replace({"Female":0,"Male":1}); d.ever_married=d.ever_married.replace({"No":0,"Yes":1}); d.Residence_type=d.Residence_type.replace({"Rural":0,"Urban":1}); d.work_type=d.work_type.replace({"Never_worked":0,"children":1,"Govt_job":2,"Self-employed":3,"Private":4}); d.smoking_status=d.smoking_status.replace({"Unknown":0,"never smoked":1,"formerly smoked":2,"smokes":3}); d.bmi=pd.to_numeric(d.bmi,errors="coerce").fillna(pd.to_numeric(d.bmi,errors="coerce").median()); d=d.rename(columns={"gender":"sex","stroke":"outcome"}); reports.append(finish(d,"Stroke","stroke.csv"))
    d=read("heart.csv").rename(columns={"target":"outcome"}); reports.append(finish(d,"Heart","heart.csv"))
    d=read("HepatitisCdata.csv").drop(columns=["Unnamed: 0"]); d.Sex=d.Sex.replace({"f":0,"m":1}); d.Category=d.Category.replace({"0=Blood Donor":0,"0s=suspect Blood Donor":0,"1=Hepatitis":1,"2=Fibrosis":1,"3=Cirrhosis":1}); d=d.rename(columns={"Sex":"sex","Category":"outcome"}); reports.append(finish(d,"Hepatitis","hepatitis.csv"))
    d=read("liver.csv").rename(columns={"Gender":"sex","Selector":"outcome"}); d.sex=d.sex.replace({"Male":1,"Female":0}); d.outcome=d.outcome.replace({2:0,1:1}); reports.append(finish(d,"Liver","liver.csv"))
    d=read("cleaned_dataset_Thyroid1.csv").rename(columns={"binaryClass":"outcome"}); d.outcome=d.outcome.replace({"P":0,"N":1}); reports.append(finish(d,"Thyroid","thyroid.csv"))
    pd.DataFrame(reports).to_csv(OUT/"summary.csv",index=False)
    print(pd.DataFrame(reports).to_string(index=False))
if __name__=="__main__": main()
