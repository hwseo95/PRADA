"""Task name -> class names, in the column order of {split}_labels.npy.
To use your own dataset, add one entry here and put the arrays under {DATA_ROOT}/{task}/."""

TASK_CLASS_NAMES = {
    "superclass": "CD,HYP,MI,NORM,STTC",
    "subclass": "AMI,CLBBB,CRBBB,ILBBB,IMI,IRBBB,ISCA,ISCI,ISC_,IVCD,LAFB/LPFB,LAO/LAE,LMI,LVH,NORM,NST_,PMI,RAO/RAE,RVH,SEHYP,STTC,WPW,_AVB",
    "form": "ABQRS,DIG,HVOLT,INVT,LNGQT,LOWT,LPR,LVOLT,NDT,NST_,NT_,PAC,PRC(S),PVC,QWAVE,STD_,STE_,TAB_,VCLVH",
    "rhythm": "AFIB,AFLT,BIGU,PACE,PSVT,SARRH,SBRAD,SR,STACH,SVARR,SVTAC,TRIGU",
    "csn": "AQW,UW,SR,WPW,2AVB,AT,VB,ARS,STTC,SA,STE,VPB,TWO,STTU,ALS,APB,2AVB1,PRIE,CCR,CR,AF,AVB,QTIE,"
           "LBBB,VEB,SVT,RBBB,1AVB,STDD,MI,AFIB,TWC,PWC,ERV,RVH,LVH,ST,JEB",
    "cpsc": "AFIB,VPC,NORM,1AVB,CRBBB,STE,PAC,CLBBB,STD",
    "physionet2017": "Normal,AF,Other,Noisy",
}

# mutually exclusive single-label tasks: LP reports argmax accuracy / macro-F1
MULTICLASS_TASKS = {"physionet2017"}


def class_names(task):
    return TASK_CLASS_NAMES[task].split(",")
