#--coding:utf-8--

import sys
sys.path.append("../")
import math
import json
import string
import numpy as np
import seaborn as sb
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict,List,Any
from datetime import datetime, date,time,timedelta


def convert_str_to_datetime(date_string=None):
    date_format = '%Y-%m-%dT%H:%M:%S%z'
    date_object = datetime.strptime(date_string, date_format)
    year=date_object.year
    month=date_object.month
    day=date_object.day
    hour=date_object.hour
    minute=date_object.minute
    second=date_object.second
    times=datetime(year=year,month=month,day=day,hour=hour,minute=minute,second=second)
    return times

def fit_depth(data=None,target=None):
    score_train={"score_train":[]}
    score_test={"score_test":[] }
    depth=[i for i in range(10,150,10)]
    x_train,x_test,y_train,y_test=train_test_split(data,target,test_size=0.30,random_state=42)

    for i in range(len(depth)):
        model=RandomForestRegressor(max_depth=depth[i],n_estimators=100,random_state=42)
        model.fit(x_train, y_train)
        score_train["score_train"].append(model.score(x_train,y_train))
        score_test["score_test"].append(model.score(x_test,y_test))
        del model
    return pd.DataFrame(score_train),pd.DataFrame(score_test),depth

def fit_n_estimators(X=None,y=None,depth=20,*args):
        
        score_train={"score_train":[]}
        score_test={"score_test":[] }
        n_estimators=[i for i in range(1,100,20)]
        x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)
        for i in range(len(n_estimators)):
            model=RandomForestRegressor(n_estimators=n_estimators[i],max_depth=depth,random_state=42)
            model.fit(x_train, y_train)
            score_train["score_train"].append(model.score(x_train,y_train))
            score_test["score_test"].append(model.score(x_test,y_test))
            del model
        
        return pd.DataFrame(score_train),pd.DataFrame(score_test),n_estimators

def convert_str_to_float(chaine:str=None)->int:
    if type(chaine)==str:
        x=float(chaine)
    else:
        x=chaine
    return x

def get_by_hour_from_datetime(datetimes:datetime=None):
    year=datetimes.year
    month=datetimes.month
    day=datetimes.day
    hour=datetimes.hour
    times=datetime(year=year,month=month,day=day,hour=hour,minute=0,second=0)
    return times

def convert_str_to_datetime_spec(date_string=None):
    date_format = '%Y-%m-%dT%H:%M'
    date_object = datetime.strptime(date_string, date_format)
    year=date_object.year
    month=date_object.month
    day=date_object.day
    hour=date_object.hour
    minute=date_object.minute
    times=datetime(year=year,month=month,day=day,hour=hour,minute=minute)+timedelta(minutes=60)
    return times


def convert_str_to_datetime_spec2(date_string=None):
    date_object=pd.to_datetime(date_string, format='%d/%m/%Y %H:%M')
    year=date_object.year
    month=date_object.month
    day=date_object.day
    hour=date_object.hour
    minute=date_object.minute
    times=datetime(year=year,month=month,day=day,hour=hour,minute=minute)
    return times

def convert_str_to_datetime_spec3(date_string=None):
    date_format =  '%Y-%m-%d %H:%M:%S'
    date_object = datetime.strptime(date_string, date_format)
    year=date_object.year
    month=date_object.month
    day=date_object.day
    hour=date_object.hour
    minute=date_object.minute
    times=datetime(year=year,month=month,day=day,hour=hour,minute=minute)-timedelta(minutes=60*2)
    return times

def extract_period_from_time(time:pd.Series, year_min,year_max, month_min,month_max, day_min,day_max, hour_min,hour_max):
    mask:List=list()
    times:List=list()
    for i in range(len(time)):
        mask.append((year_min<=time.loc[i].year<=year_max) & (month_min<=time.loc[i].month<=month_max) &
                   (day_min<=time.loc[i].day<=day_max) & (hour_min<=time.loc[i].hour<=hour_max))
        if mask[i]:
            times.append(time.loc[i].time().strftime("%H:%M:%S"))
    return mask,times


def generate_data(name_path=None, header=0, sep=None, formats="csv"):
    with open(f"{name_path}.{formats}", 'rb') as f:
        if formats == "csv":
            data = pd.read_csv(f, sep=";", encoding='utf-8', header=header)
        elif formats == "xls":
            data = pd.read_excel(f, header=header)
        else:
            Exception("Not found")

    if "Datetime" in list(data.columns):
        data = data.rename(columns={"Datetime": "time"})
    if "DateTime" in list(data.columns):
        data = data.rename(columns={"DateTime": "time"})
    if "Measured & Upscaled" in list(data.columns):
        data = data.rename(columns={"Measured & Upscaled": "power"})
    if "Real-time Upscaled Measurement [MW]" in list(data.columns):
        data = data.rename(columns={"Real-time Upscaled Measurement [MW]": "power"})

    data = data.dropna().reset_index(drop=True)
    if "time" in list(data.columns):
        # data=data.sort_values(by="time",ascending=True)
        pass
    features = data.columns
    print(features)
    print(data.shape)
    return data, features


def generate_data_meteo_namur(name_path=None, sep=None, formats="csv"):
    rows: List[List] = list()

    with open(f"{name_path}.{formats}", 'rb') as f:
        file = f.readlines()

    for line in file:
        row = line.decode("utf8").replace("\n", "")
        row = row.replace("\r", "").split(sep)
        if len(row)==18:
            rows.append(row)
        else:
            pass

    # put curcor in second 4 rows
    height = len(rows)
    data_frame: Dict[str, List] = {col: [] for col in rows[0]}

    for col in rows[0]:
        for i in range(1, height):
            data_frame[col].append(rows[i][rows[0].index(col)])
    data = pd.DataFrame(data_frame)
    data = data.dropna().reset_index(drop=True)
    features = data.columns
    # convert float to int
    for col in data.columns:
        if col != "time":
            data[col] = data[col].apply(convert_str_to_float)

    print(data.shape)
    return data

def get_max_value_to_pdSeries(Series=None):
    max_value = Series.max()
    return max_value

def standardize(Series=None):
    if get_max_value_to_pdSeries(Series=Series)!=0:
        value=Series/get_max_value_to_pdSeries(Series=Series)
    else:
        value=Series
    return value

def fill_underscore(x):
    value=remove_whitespace(x)
    if value=="--":
        value=0
    return value

def remove_whitespace(x):
        try:
            x = ''.join(x.split())
        except:
            pass
        return x


def vizualization(data=None, year=None, month: Dict = None, day: Dict = None,hour=[0,23]):
    legend: List = list()
    Times = data.time
    df = data.drop(columns=["time"])
    mask, times = extract_period_from_time(time=Times, year_min=year, year_max=year,
                                           month_min=month[0], month_max=month[1],
                                           day_min=day[0], day_max=day[1],
                                           hour_min=hour[0], hour_max=hour[1])
    plt.figure(num=1, figsize=[20, 12])
    for col in list(df.columns):
        value = standardize(Series=df[col][mask])
        plt.plot(Times[mask], value)
        legend.append(col)
    plt.legend(legend)
    plt.show()

def vizualization_sun_position(data=None, year=None, month: Dict = None, day: Dict = None,hour=[0,23]):
    Times = data.time
    df = data.drop(columns=["time"])
    mask, times = extract_period_from_time(time=Times, year_min=year, year_max=year,
                                           month_min=month[0], month_max=month[1],
                                           day_min=day[0], day_max=day[1],
                                           hour_min=hour[0], hour_max=hour[1])
    plt.figure(num=1, figsize=[20, 12])
    plt.plot(data[mask].azimuth,data[mask].elevation,"m")
    plt.title("Sun position")
    plt.xlabel("Azimuth")
    plt.ylabel("Elevation")
    ref=data[mask]['direct_normal_irradiance_instant (W/m²)'].max()
    temp=data[mask][data[mask]['direct_normal_irradiance_instant (W/m²)']==ref]
    E=temp.loc[:,"elevation"]
    A=temp.loc[:,"azimuth"]
    plt.plot(A,E,"r",marker="*")
    return E,A

def decalage_temporel(data=None,REGION_METEO=None,inv_=0):
    decalage:Dict[str,Dict]=[{area:[] for area in REGION_METEO},
                             {"decal":[i for i in range(-5,6)]}]
    ATTRIBUT=['direct_normal_irradiance_instant (W/m²)',
              'shortwave_radiation_instant (W/m²)',
              'diffuse_radiation_instant (W/m²)',
              'direct_radiation_instant (W/m²)',
              'azimuth']
    print(ATTRIBUT[inv_])
    for area in REGION_METEO:
        for decal in range(-5,6):
            if decal==0:
                dni_instant=data[area][ATTRIBUT[inv_]].values
                power=data[area]["power"].values
                correlation=np.corrcoef(dni_instant, power)[0, 1]
                decalage[0][area].append(correlation)
            elif decal<0:
                dni_instant=data[area][ATTRIBUT[inv_]][:decal].values
                power=data[area]["power"][-decal:].values
                correlation=np.corrcoef(dni_instant, power)[0, 1]
                decalage[0][area].append(correlation)
            else:
                dni_instant=data[area][ATTRIBUT[inv_]][decal:].values
                power=data[area]["power"][:-decal].values
                correlation=np.corrcoef(dni_instant, power)[0, 1]
                decalage[0][area].append(correlation)
    
    #!>----------------------------------------------------------<!
    
    #Affichage
    plt.figure(num=1,figsize=(20,8))
    legend=[]
    for area in REGION_METEO:
        plt.plot(decalage[1]["decal"],decalage[0][area])
        legend.append(area)
    plt.legend(legend)
    plt.title(f"Evaluation du décalage de {ATTRIBUT[inv_]}")
    plt.xlabel("Décalge temporel")
    plt.ylabel("Correlation")
    plt.show()
    return decalage


def get_data_sun_position():
    data={year:pd.DataFrame for year in range(2018,2024)}
    for year in range(2018,2024):
        path=f"Database/Sun_database/sunpath_{year}.csv"
        with open(path, 'rb') as f:
            azimut=pd.read_csv(f,sep=";")
            height=azimut.shape[0]
            #remove the first and last column
            width=azimut.shape[1]-2
            assert width%2==0

        COLUMNS=list(azimut.columns)
        DATES=azimut[COLUMNS[0]].values.tolist()

        DATETIMES=[]
        ELEVATION=[]
        AZIMUTH=[]
        for k,date in enumerate(DATES):
            for v in range(0,int(width),2):
                assert remove_whitespace(COLUMNS[v+1][0])=="E"
                assert remove_whitespace(COLUMNS[v+2][0])=="A"
                assert COLUMNS[v+1][1:]==COLUMNS[v+2][1:]
                #print(COLUMNS[v+1][1:])
                DATETIMES.append(convert_str_to_datetime_spec3(date+" "+remove_whitespace(COLUMNS[v+1][1:])))
                ELEVATION.append(azimut[COLUMNS[v+1]].values.tolist()[k])
                AZIMUTH.append(azimut[COLUMNS[v+2]].values.tolist()[k])
                #print(f"Time:{DATETIMES}\nElavation:{ELEVATION}\nAzimuth:{AZIMUTH}\n")
        data_sun_position=pd.DataFrame({"time":DATETIMES,"elevation":ELEVATION,"azimuth":AZIMUTH}).sort_values(by="time",ascending=True)
        #fill underscore
        data_sun_position.elevation=data_sun_position.elevation.apply(fill_underscore)
        data_sun_position.azimuth=data_sun_position.azimuth.apply(fill_underscore)

        #convert str to int
        data_sun_position.elevation=data_sun_position.elevation.apply(convert_str_to_float)
        data_sun_position.azimuth=data_sun_position.azimuth.apply(convert_str_to_float)
        data[year]=data_sun_position
        
    return data

def Cosinus_zenith(x):
    if x<0:
        return 0
    else:
        return math.cos((90-x)*math.pi/180)
    
def Relu(x):
    if x<0:
        return 0
    else:
        return x