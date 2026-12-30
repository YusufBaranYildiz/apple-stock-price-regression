{
 "metadata": {
  "kernelspec": {
   "language": "python",
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.13.16",
   "mimetype": "text/x-python",
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "pygments_lexer": "ipython3",
   "nbconvert_exporter": "python",
   "file_extension": ".py"
  },
  "kaggle": {
   "accelerator": "none",
   "dataSources": [],
   "dockerImageVersionId": 28755,
   "isInternetEnabled": false,
   "language": "python",
   "sourceType": "notebook",
   "isGpuEnabled": false
  }
 },
 "nbformat_minor": 4,
 "nbformat": 4,
 "cells": [
  {
   "cell_type": "markdown",
   "source": [
    "## Amaç\n",
    "\n",
    "Bu çalışmanın amacı, Apple hisse senedinin 2010-2020 dönemindeki kapanış fiyatını gecikmeli değerlerle tahmin etmek ve birçok regresyon modelini kronolojik eğitim-test ayrımıyla karşılaştırmaktır. Fiyat sütunları sayısal biçime dönüştürülmüş, `Lag_1` ile `Lag_3` özellikleri üretilmiş ve LSTM modeli için 60 günlük girdi pencereleri de hazırlanmıştır."
   ],
   "metadata": {}
  },
  {
   "cell_type": "code",
   "source": "import pandas as pd",
   "metadata": {
    "_uuid": "8f2839f25d086af736a60e9eeb907d3b93b6e0e5",
    "_cell_guid": "b1076dfc-b9ad-4769-8c92-a6c4dae69d19",
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:26.374190Z",
     "iopub.execute_input": "2026-12-26T21:59:26.374533Z",
     "iopub.status.idle": "2026-12-26T21:59:26.378463Z",
     "shell.execute_reply.started": "2026-12-26T21:59:26.374510Z",
     "shell.execute_reply": "2026-12-26T21:59:26.377846Z"
    }
   },
   "outputs": [],
   "execution_count": 33
  },
  {
   "cell_type": "code",
   "source": "df = pd.read_csv('/kaggle/input/datasets/yusufbaranyildiz/stockol/apple_stock_data.csv')",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:26.670827Z",
     "iopub.execute_input": "2026-12-26T21:59:26.671570Z",
     "iopub.status.idle": "2026-12-26T21:59:26.684592Z",
     "shell.execute_reply.started": "2026-12-26T21:59:26.671543Z",
     "shell.execute_reply": "2026-12-26T21:59:26.683919Z"
    }
   },
   "outputs": [],
   "execution_count": 34
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:26.973981Z",
     "iopub.execute_input": "2026-12-26T21:59:26.974399Z",
     "iopub.status.idle": "2026-12-26T21:59:26.983392Z",
     "shell.execute_reply.started": "2026-12-26T21:59:26.974375Z",
     "shell.execute_reply": "2026-12-26T21:59:26.982747Z"
    }
   },
   "outputs": [
    {
     "execution_count": 35,
     "output_type": "execute_result",
     "data": {
      "text/plain": "         Date  Close/Last     Volume      Open      High       Low\n0  02/28/2020     $273.36  106721200   $257.26   $278.41   $256.37\n1  02/27/2020     $273.52   80151380    $281.1      $286   $272.96\n2  02/26/2020     $292.65   49678430   $286.53   $297.88    $286.5\n3  02/25/2020     $288.08   57668360   $300.95   $302.53   $286.13\n4  02/24/2020     $298.18   55548830   $297.26   $304.18   $289.23",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Date</th>\n      <th>Close/Last</th>\n      <th>Volume</th>\n      <th>Open</th>\n      <th>High</th>\n      <th>Low</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>02/28/2020</td>\n      <td>$273.36</td>\n      <td>106721200</td>\n      <td>$257.26</td>\n      <td>$278.41</td>\n      <td>$256.37</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>02/27/2020</td>\n      <td>$273.52</td>\n      <td>80151380</td>\n      <td>$281.1</td>\n      <td>$286</td>\n      <td>$272.96</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>02/26/2020</td>\n      <td>$292.65</td>\n      <td>49678430</td>\n      <td>$286.53</td>\n      <td>$297.88</td>\n      <td>$286.5</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>02/25/2020</td>\n      <td>$288.08</td>\n      <td>57668360</td>\n      <td>$300.95</td>\n      <td>$302.53</td>\n      <td>$286.13</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>02/24/2020</td>\n      <td>$298.18</td>\n      <td>55548830</td>\n      <td>$297.26</td>\n      <td>$304.18</td>\n      <td>$289.23</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 35
  },
  {
   "cell_type": "code",
   "source": "df.isnull().sum()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:27.244207Z",
     "iopub.execute_input": "2026-12-26T21:59:27.244747Z",
     "iopub.status.idle": "2026-12-26T21:59:27.251130Z",
     "shell.execute_reply.started": "2026-12-26T21:59:27.244726Z",
     "shell.execute_reply": "2026-12-26T21:59:27.250586Z"
    }
   },
   "outputs": [
    {
     "execution_count": 36,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Date           0\n Close/Last    0\n Volume        0\n Open          0\n High          0\n Low           0\ndtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 36
  },
  {
   "cell_type": "code",
   "source": "df.shape",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:27.536792Z",
     "iopub.execute_input": "2026-12-26T21:59:27.537337Z",
     "iopub.status.idle": "2026-12-26T21:59:27.542650Z",
     "shell.execute_reply.started": "2026-12-26T21:59:27.537316Z",
     "shell.execute_reply": "2026-12-26T21:59:27.541712Z"
    }
   },
   "outputs": [
    {
     "execution_count": 37,
     "output_type": "execute_result",
     "data": {
      "text/plain": "(2518, 6)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 37
  },
  {
   "cell_type": "code",
   "source": "df['Date'] = pd.to_datetime(df['Date'])\ndf.set_index('Date', inplace=True)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:27.881868Z",
     "iopub.execute_input": "2026-12-26T21:59:27.882231Z",
     "iopub.status.idle": "2026-12-26T21:59:27.892616Z",
     "shell.execute_reply.started": "2026-12-26T21:59:27.882209Z",
     "shell.execute_reply": "2026-12-26T21:59:27.891875Z"
    }
   },
   "outputs": [],
   "execution_count": 38
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:28.512275Z",
     "iopub.execute_input": "2026-12-26T21:59:28.512555Z",
     "iopub.status.idle": "2026-12-26T21:59:28.521887Z",
     "shell.execute_reply.started": "2026-12-26T21:59:28.512535Z",
     "shell.execute_reply": "2026-12-26T21:59:28.521199Z"
    }
   },
   "outputs": [
    {
     "execution_count": 39,
     "output_type": "execute_result",
     "data": {
      "text/plain": "           Close/Last     Volume      Open      High       Low\nDate                                                          \n2020-02-28    $273.36  106721200   $257.26   $278.41   $256.37\n2020-02-27    $273.52   80151380    $281.1      $286   $272.96\n2020-02-26    $292.65   49678430   $286.53   $297.88    $286.5\n2020-02-25    $288.08   57668360   $300.95   $302.53   $286.13\n2020-02-24    $298.18   55548830   $297.26   $304.18   $289.23",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Close/Last</th>\n      <th>Volume</th>\n      <th>Open</th>\n      <th>High</th>\n      <th>Low</th>\n    </tr>\n    <tr>\n      <th>Date</th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>2020-02-28</th>\n      <td>$273.36</td>\n      <td>106721200</td>\n      <td>$257.26</td>\n      <td>$278.41</td>\n      <td>$256.37</td>\n    </tr>\n    <tr>\n      <th>2020-02-27</th>\n      <td>$273.52</td>\n      <td>80151380</td>\n      <td>$281.1</td>\n      <td>$286</td>\n      <td>$272.96</td>\n    </tr>\n    <tr>\n      <th>2020-02-26</th>\n      <td>$292.65</td>\n      <td>49678430</td>\n      <td>$286.53</td>\n      <td>$297.88</td>\n      <td>$286.5</td>\n    </tr>\n    <tr>\n      <th>2020-02-25</th>\n      <td>$288.08</td>\n      <td>57668360</td>\n      <td>$300.95</td>\n      <td>$302.53</td>\n      <td>$286.13</td>\n    </tr>\n    <tr>\n      <th>2020-02-24</th>\n      <td>$298.18</td>\n      <td>55548830</td>\n      <td>$297.26</td>\n      <td>$304.18</td>\n      <td>$289.23</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 39
  },
  {
   "cell_type": "code",
   "source": "df.info()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T21:59:31.161186Z",
     "iopub.execute_input": "2026-12-26T21:59:31.161589Z",
     "iopub.status.idle": "2026-12-26T21:59:31.172230Z",
     "shell.execute_reply.started": "2026-12-26T21:59:31.161565Z",
     "shell.execute_reply": "2026-12-26T21:59:31.171382Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "<class 'pandas.core.frame.DataFrame'>\nDatetimeIndex: 2518 entries, 2020-02-28 to 2010-03-01\nData columns (total 5 columns):\n #   Column       Non-Null Count  Dtype \n---  ------       --------------  ----- \n 0    Close/Last  2518 non-null   object\n 1    Volume      2518 non-null   int64 \n 2    Open        2518 non-null   object\n 3    High        2518 non-null   object\n 4    Low         2518 non-null   object\ndtypes: int64(1), object(4)\nmemory usage: 118.0+ KB\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 40
  },
  {
   "cell_type": "code",
   "source": "df.columns = df.columns.str.strip()\n\ncols = [\"Close/Last\", \"Open\", \"High\", \"Low\"]\nfor col in cols:\n    df[col] = pd.to_numeric(\n        df[col].astype(str).str.replace(r\"[$,\\s]\", \"\", regex=True),\n        errors=\"coerce\"\n    )\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:00:17.751809Z",
     "iopub.execute_input": "2026-12-26T22:00:17.752610Z",
     "iopub.status.idle": "2026-12-26T22:00:17.776524Z",
     "shell.execute_reply.started": "2026-12-26T22:00:17.752582Z",
     "shell.execute_reply": "2026-12-26T22:00:17.775700Z"
    }
   },
   "outputs": [],
   "execution_count": 42
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:00:31.761823Z",
     "iopub.execute_input": "2026-12-26T22:00:31.762229Z",
     "iopub.status.idle": "2026-12-26T22:00:31.773851Z",
     "shell.execute_reply.started": "2026-12-26T22:00:31.762204Z",
     "shell.execute_reply": "2026-12-26T22:00:31.773138Z"
    }
   },
   "outputs": [
    {
     "execution_count": 43,
     "output_type": "execute_result",
     "data": {
      "text/plain": "            Close/Last     Volume    Open    High     Low\nDate                                                     \n2020-02-28      273.36  106721200  257.26  278.41  256.37\n2020-02-27      273.52   80151380  281.10  286.00  272.96\n2020-02-26      292.65   49678430  286.53  297.88  286.50\n2020-02-25      288.08   57668360  300.95  302.53  286.13\n2020-02-24      298.18   55548830  297.26  304.18  289.23",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Close/Last</th>\n      <th>Volume</th>\n      <th>Open</th>\n      <th>High</th>\n      <th>Low</th>\n    </tr>\n    <tr>\n      <th>Date</th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>2020-02-28</th>\n      <td>273.36</td>\n      <td>106721200</td>\n      <td>257.26</td>\n      <td>278.41</td>\n      <td>256.37</td>\n    </tr>\n    <tr>\n      <th>2020-02-27</th>\n      <td>273.52</td>\n      <td>80151380</td>\n      <td>281.10</td>\n      <td>286.00</td>\n      <td>272.96</td>\n    </tr>\n    <tr>\n      <th>2020-02-26</th>\n      <td>292.65</td>\n      <td>49678430</td>\n      <td>286.53</td>\n      <td>297.88</td>\n      <td>286.50</td>\n    </tr>\n    <tr>\n      <th>2020-02-25</th>\n      <td>288.08</td>\n      <td>57668360</td>\n      <td>300.95</td>\n      <td>302.53</td>\n      <td>286.13</td>\n    </tr>\n    <tr>\n      <th>2020-02-24</th>\n      <td>298.18</td>\n      <td>55548830</td>\n      <td>297.26</td>\n      <td>304.18</td>\n      <td>289.23</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 43
  },
  {
   "cell_type": "code",
   "source": "df.info()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:09:11.169745Z",
     "iopub.execute_input": "2026-12-26T22:09:11.170615Z",
     "iopub.status.idle": "2026-12-26T22:09:11.180919Z",
     "shell.execute_reply.started": "2026-12-26T22:09:11.170586Z",
     "shell.execute_reply": "2026-12-26T22:09:11.180194Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "<class 'pandas.core.frame.DataFrame'>\nDatetimeIndex: 2518 entries, 2020-02-28 to 2010-03-01\nData columns (total 5 columns):\n #   Column      Non-Null Count  Dtype  \n---  ------      --------------  -----  \n 0   Close/Last  2518 non-null   float64\n 1   Volume      2518 non-null   int64  \n 2   Open        2518 non-null   float64\n 3   High        2518 non-null   float64\n 4   Low         2518 non-null   float64\ndtypes: float64(4), int64(1)\nmemory usage: 118.0 KB\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 44
  },
  {
   "cell_type": "code",
   "source": "df = df.sort_index()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:13:56.349472Z",
     "iopub.execute_input": "2026-12-26T22:13:56.349943Z",
     "iopub.status.idle": "2026-12-26T22:13:56.361510Z",
     "shell.execute_reply.started": "2026-12-26T22:13:56.349913Z",
     "shell.execute_reply": "2026-12-26T22:13:56.360838Z"
    }
   },
   "outputs": [],
   "execution_count": 45
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:14:03.140363Z",
     "iopub.execute_input": "2026-12-26T22:14:03.140966Z",
     "iopub.status.idle": "2026-12-26T22:14:03.151013Z",
     "shell.execute_reply.started": "2026-12-26T22:14:03.140941Z",
     "shell.execute_reply": "2026-12-26T22:14:03.150400Z"
    }
   },
   "outputs": [
    {
     "execution_count": 46,
     "output_type": "execute_result",
     "data": {
      "text/plain": "            Close/Last     Volume     Open     High      Low\nDate                                                        \n2010-03-01     29.8557  137312041  29.3928  29.9286  29.3500\n2010-03-02     29.8357  141486282  29.9900  30.1186  29.6771\n2010-03-03     29.9043   92846488  29.8486  29.9814  29.7057\n2010-03-04     30.1014   89591907  29.8971  30.1314  29.8043\n2010-03-05     31.2786  224647427  30.7057  31.3857  30.6614",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Close/Last</th>\n      <th>Volume</th>\n      <th>Open</th>\n      <th>High</th>\n      <th>Low</th>\n    </tr>\n    <tr>\n      <th>Date</th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>2010-03-01</th>\n      <td>29.8557</td>\n      <td>137312041</td>\n      <td>29.3928</td>\n      <td>29.9286</td>\n      <td>29.3500</td>\n    </tr>\n    <tr>\n      <th>2010-03-02</th>\n      <td>29.8357</td>\n      <td>141486282</td>\n      <td>29.9900</td>\n      <td>30.1186</td>\n      <td>29.6771</td>\n    </tr>\n    <tr>\n      <th>2010-03-03</th>\n      <td>29.9043</td>\n      <td>92846488</td>\n      <td>29.8486</td>\n      <td>29.9814</td>\n      <td>29.7057</td>\n    </tr>\n    <tr>\n      <th>2010-03-04</th>\n      <td>30.1014</td>\n      <td>89591907</td>\n      <td>29.8971</td>\n      <td>30.1314</td>\n      <td>29.8043</td>\n    </tr>\n    <tr>\n      <th>2010-03-05</th>\n      <td>31.2786</td>\n      <td>224647427</td>\n      <td>30.7057</td>\n      <td>31.3857</td>\n      <td>30.6614</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 46
  },
  {
   "cell_type": "code",
   "source": "from numpy.lib.stride_tricks import sliding_window_view",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:18:53.782315Z",
     "iopub.execute_input": "2026-12-26T22:18:53.782570Z",
     "iopub.status.idle": "2026-12-26T22:18:53.786509Z",
     "shell.execute_reply.started": "2026-12-26T22:18:53.782550Z",
     "shell.execute_reply": "2026-12-26T22:18:53.785790Z"
    }
   },
   "outputs": [],
   "execution_count": 51
  },
  {
   "cell_type": "code",
   "source": "df = df.sort_index()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:17:46.103581Z",
     "iopub.execute_input": "2026-12-26T22:17:46.104007Z",
     "iopub.status.idle": "2026-12-26T22:17:46.109648Z",
     "shell.execute_reply.started": "2026-12-26T22:17:46.103981Z",
     "shell.execute_reply": "2026-12-26T22:17:46.108788Z"
    }
   },
   "outputs": [],
   "execution_count": 47
  },
  {
   "cell_type": "code",
   "source": "df.columns = df.columns.str.strip()\ndf = df.sort_index()\ncols = [\"Close/Last\", \"Open\", \"High\", \"Low\"]\ndf[cols] = df[cols].replace(r\"[$,\\s]\", \"\", regex=True).astype(float)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:18:01.581366Z",
     "iopub.execute_input": "2026-12-26T22:18:01.581973Z",
     "iopub.status.idle": "2026-12-26T22:18:01.589390Z",
     "shell.execute_reply.started": "2026-12-26T22:18:01.581949Z",
     "shell.execute_reply": "2026-12-26T22:18:01.588564Z"
    }
   },
   "outputs": [],
   "execution_count": 48
  },
  {
   "cell_type": "code",
   "source": "df[\"Lag_1\"], df[\"Lag_2\"], df[\"Lag_3\"] = df[\"Close/Last\"].shift(1), df[\"Close/Last\"].shift(2), df[\"Close/Last\"].shift(3)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:18:15.443178Z",
     "iopub.execute_input": "2026-12-26T22:18:15.443873Z",
     "iopub.status.idle": "2026-12-26T22:18:15.449475Z",
     "shell.execute_reply.started": "2026-12-26T22:18:15.443847Z",
     "shell.execute_reply": "2026-12-26T22:18:15.448645Z"
    }
   },
   "outputs": [],
   "execution_count": 49
  },
  {
   "cell_type": "code",
   "source": "X_lin = df[[\"Lag_1\", \"Lag_2\", \"Lag_3\"]].iloc[60:]\nX_lstm = sliding_window_view(df[\"Close/Last\"].values[:-1], 60)[..., None].copy()\ny = df[\"Close/Last\"].values[60:]",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:18:56.799041Z",
     "iopub.execute_input": "2026-12-26T22:18:56.799704Z",
     "iopub.status.idle": "2026-12-26T22:18:56.805860Z",
     "shell.execute_reply.started": "2026-12-26T22:18:56.799680Z",
     "shell.execute_reply": "2026-12-26T22:18:56.805303Z"
    }
   },
   "outputs": [],
   "execution_count": 52
  },
  {
   "cell_type": "code",
   "source": "import pandas as pd\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error\nfrom sklearn.linear_model import (\n    LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, SGDRegressor\n)\nfrom sklearn.tree import DecisionTreeRegressor\nfrom sklearn.ensemble import (\n    RandomForestRegressor, ExtraTreesRegressor,\n    GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor\n)\nfrom sklearn.neighbors import KNeighborsRegressor\nfrom sklearn.svm import SVR\n\n\ndef algo_test(x, y, test_size=0.2, shuffle=False):\n    x_train, x_test, y_train, y_test = train_test_split(\n        x, y, test_size=test_size, shuffle=shuffle,\n        **({\"random_state\": 42} if shuffle else {})\n    )\n\n    modeller = [\n        (\"LinearRegression\", LinearRegression()),\n        (\"Ridge\", make_pipeline(StandardScaler(), Ridge())),\n        (\"Lasso\", make_pipeline(StandardScaler(), Lasso(max_iter=10000))),\n        (\"ElasticNet\", make_pipeline(StandardScaler(), ElasticNet(max_iter=10000))),\n        (\"HuberRegressor\", make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))),\n        (\"SGDRegressor\", make_pipeline(StandardScaler(), SGDRegressor(random_state=42))),\n        (\"SVR (linear)\", make_pipeline(StandardScaler(), SVR(kernel=\"linear\", C=100))),\n        (\"KNeighbors\", make_pipeline(StandardScaler(), KNeighborsRegressor())),\n        (\"DecisionTree\", DecisionTreeRegressor(random_state=42)),\n        (\"Bagging\", BaggingRegressor(random_state=42)),\n        (\"RandomForest\", RandomForestRegressor(random_state=42)),\n        (\"ExtraTrees\", ExtraTreesRegressor(random_state=42)),\n        (\"AdaBoost\", AdaBoostRegressor(random_state=42)),\n        (\"GradientBoosting\", GradientBoostingRegressor(random_state=42)),\n    ]\n\n    try:\n        from xgboost import XGBRegressor\n        modeller.append((\"XGBoost\", XGBRegressor(random_state=42)))\n    except ImportError:\n        pass\n\n    sonuclar = []\n    if hasattr(x_test, \"columns\") and \"Lag_1\" in x_test.columns:\n        sonuclar.append({\n            \"Model\": \"Naive (Lag_1)\",\n            \"R_Squared\": r2_score(y_test, x_test[\"Lag_1\"]),\n            \"RMSE\": mean_squared_error(y_test, x_test[\"Lag_1\"]) ** 0.5,\n            \"MAE\": mean_absolute_error(y_test, x_test[\"Lag_1\"]),\n        })\n\n    for isim, model in modeller:\n        model.fit(x_train, y_train)\n        pred = model.predict(x_test)\n        sonuclar.append({\n            \"Model\": isim,\n            \"R_Squared\": r2_score(y_test, pred),\n            \"RMSE\": mean_squared_error(y_test, pred) ** 0.5,\n            \"MAE\": mean_absolute_error(y_test, pred),\n        })\n\n    return (\n        pd.DataFrame(sonuclar)\n        .sort_values(\"R_Squared\", ascending=False)\n        .reset_index(drop=True)\n    )\n\n\nalgo_test(X_lin, y)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-26T22:29:21.074398Z",
     "iopub.execute_input": "2026-12-26T22:29:21.075082Z",
     "iopub.status.idle": "2026-12-26T22:29:25.264706Z",
     "shell.execute_reply.started": "2026-12-26T22:29:21.075042Z",
     "shell.execute_reply": "2026-12-26T22:29:25.263212Z"
    }
   },
   "outputs": [
    {
     "execution_count": 55,
     "output_type": "execute_result",
     "data": {
      "text/plain": "               Model  R_Squared       RMSE        MAE\n0   LinearRegression   0.992052   3.731293   2.654915\n1     HuberRegressor   0.992045   3.732969   2.651477\n2      Naive (Lag_1)   0.992031   3.736261   2.656687\n3       SVR (linear)   0.992016   3.739610   2.659163\n4              Ridge   0.991766   3.797840   2.704428\n5       SGDRegressor   0.989591   4.270062   3.085463\n6              Lasso   0.984974   5.130354   4.189834\n7         ElasticNet   0.772962  19.942328  18.335781\n8       RandomForest  -0.504532  51.336630  34.019420\n9       DecisionTree  -0.506587  51.371677  34.165986\n10  GradientBoosting  -0.516393  51.538590  34.247544\n11        ExtraTrees  -0.532595  51.813194  34.564978\n12           Bagging  -0.538637  51.915226  34.728524\n13           XGBoost  -0.581627  52.635500  35.579819\n14        KNeighbors  -0.590261  52.778958  35.712587\n15          AdaBoost  -0.721607  54.915336  38.169031",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Model</th>\n      <th>R_Squared</th>\n      <th>RMSE</th>\n      <th>MAE</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>LinearRegression</td>\n      <td>0.992052</td>\n      <td>3.731293</td>\n      <td>2.654915</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>HuberRegressor</td>\n      <td>0.992045</td>\n      <td>3.732969</td>\n      <td>2.651477</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>Naive (Lag_1)</td>\n      <td>0.992031</td>\n      <td>3.736261</td>\n      <td>2.656687</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>SVR (linear)</td>\n      <td>0.992016</td>\n      <td>3.739610</td>\n      <td>2.659163</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>Ridge</td>\n      <td>0.991766</td>\n      <td>3.797840</td>\n      <td>2.704428</td>\n    </tr>\n    <tr>\n      <th>5</th>\n      <td>SGDRegressor</td>\n      <td>0.989591</td>\n      <td>4.270062</td>\n      <td>3.085463</td>\n    </tr>\n    <tr>\n      <th>6</th>\n      <td>Lasso</td>\n      <td>0.984974</td>\n      <td>5.130354</td>\n      <td>4.189834</td>\n    </tr>\n    <tr>\n      <th>7</th>\n      <td>ElasticNet</td>\n      <td>0.772962</td>\n      <td>19.942328</td>\n      <td>18.335781</td>\n    </tr>\n    <tr>\n      <th>8</th>\n      <td>RandomForest</td>\n      <td>-0.504532</td>\n      <td>51.336630</td>\n      <td>34.019420</td>\n    </tr>\n    <tr>\n      <th>9</th>\n      <td>DecisionTree</td>\n      <td>-0.506587</td>\n      <td>51.371677</td>\n      <td>34.165986</td>\n    </tr>\n    <tr>\n      <th>10</th>\n      <td>GradientBoosting</td>\n      <td>-0.516393</td>\n      <td>51.538590</td>\n      <td>34.247544</td>\n    </tr>\n    <tr>\n      <th>11</th>\n      <td>ExtraTrees</td>\n      <td>-0.532595</td>\n      <td>51.813194</td>\n      <td>34.564978</td>\n    </tr>\n    <tr>\n      <th>12</th>\n      <td>Bagging</td>\n      <td>-0.538637</td>\n      <td>51.915226</td>\n      <td>34.728524</td>\n    </tr>\n    <tr>\n      <th>13</th>\n      <td>XGBoost</td>\n      <td>-0.581627</td>\n      <td>52.635500</td>\n      <td>35.579819</td>\n    </tr>\n    <tr>\n      <th>14</th>\n      <td>KNeighbors</td>\n      <td>-0.590261</td>\n      <td>52.778958</td>\n      <td>35.712587</td>\n    </tr>\n    <tr>\n      <th>15</th>\n      <td>AdaBoost</td>\n      <td>-0.721607</td>\n      <td>54.915336</td>\n      <td>38.169031</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 55
  },
  {
   "cell_type": "code",
   "source": "",
   "metadata": {
    "trusted": true
   },
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "source": [
    "## Sonuç\n",
    "\n",
    "Kronolojik testte LinearRegression R² = 0,9921 ve RMSE = 3,7313 üretirken yalnızca bir önceki fiyatı kullanan Naive model 0,9920 R² elde etti. Huber, Ridge, doğrusal SVR ve SGD da 0,990-0,992 bandında kaldı. Random Forest -0,5045, Decision Tree -0,5066, Gradient Boosting -0,5164 ve XGBoost -0,5816 gibi ağaç tabanlı modeller negatif test R² değerleriyle başarısız oldu. Yüksek doğrusal skorlar, modelin öğrendiği bilginin büyük ölçüde bir önceki fiyatı taşımaktan geldiğini gösteriyor. Naive modelle neredeyse aynı sonuç, katma değerin çok sınırlı olduğuna işaret ediyor. LSTM için veri pencereleri hazırlanmış ancak bir LSTM modeli eğitilip değerlendirilmemiştir, bu nedenle defterde tamamlanmış bir hibrit model karşılaştırması bulunmuyor."
   ],
   "metadata": {}
  }
 ]
}
