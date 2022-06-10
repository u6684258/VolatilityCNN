"""
This example python script shows how to download the Historical Future Order Book level 2 Data via API.
The data download API is part of the Binance API (https://binance-docs.github.io/apidocs/spot/en/#general-api-information).
For how to use it, you may find info there with more examples, especially SIGNED Endpoint security as in https://binance-docs.github.io/apidocs/spot/en/#signed-trade-user_data-and-margin-endpoint-security
For accessing Futures data, the API account also needs to open a Futures account.
Make sure that the API key has been whitelisted to access the data.
"""

# install the following required packages
import os
import requests
import time
import hashlib
import hmac
from urllib.parse import urlencode
from datetime import datetime, date, timedelta
import urllib.request
from zipfile import ZipFile
from tqdm import tqdm

S_URL_V1 = "https://api.binance.com/sapi/v1"

# Replace the API Key and secret_key with your API Key and secret_key
api_key = 'BA9k8zopGxWkTBukpmYrN1vWDtprwXzwAgt8a08bQVJ813mppjdONi8N9cJGnlR2'  #update with your own api_key
secret_key  = 'goko8DkLKIDhFyqBgliYpk7AiYWX7pyMDlZpafnCfgwgoiBnJzSN8ZvKxJ6tW0Lf'  #update with your own secret_key


#Function to genarate the signature
def _sign(params={}):
    data = params.copy()
    ts = str(int(1000 * time.time()))
    data.update({"timestamp": ts})
    h = urlencode(data)
    h= h.replace("%40", "@")

    b = bytearray()
    b.extend(secret_key.encode())

    signature = hmac.new(b, msg=h.encode('utf-8'), digestmod=hashlib.sha256).hexdigest()
    sig = {"signature": signature}

    return data, sig

#Function to genarate the download ID
def post(path, params={}):
    sign = _sign(params)
    query = urlencode(sign[0]) + "&" + urlencode(sign[1])
    url = "%s?%s" % (path, query)
    header = {"X-MBX-APIKEY": api_key}
    resultPostFunction = requests.post(url, headers=header,
        timeout=30, verify=True)
    return resultPostFunction

#Function to genarate the download link
def get(path, params):
    sign = _sign(params)
    query = urlencode(sign[0]) + "&" + urlencode(sign[1])
    url = "%s?%s" % (path, query)
    header = {"X-MBX-APIKEY": api_key}
    resultGetFunction = requests.get(url, headers=header, \
        timeout=30, verify=True)
    return resultGetFunction

def get_data(start, end):
    print(f"script requesting orderbook data from {start} to {end}")
    timestamp = str(int(1000 * time.time())) # current timestamp which serves as an input for the params variable
    # Specify the four input parameters below:
    start_time = int(datetime.strptime(start, "%Y-%m-%d").timestamp())*1000
    end_time = int(datetime.strptime(end, "%Y-%m-%d").timestamp())*1000
    paramsToObtainDownloadID = {"symbol": 'BTCUSDT',    #specify the symbol name
          "startTime": start_time, #specify the starttime
          "endTime": end_time,   #specify the endtime
          "dataType": 'T_DEPTH',      #specify the dataType to be downloaded
          "recvWindow": 50000,
          "timestamp": timestamp}
    # call the "post" function to obtain the download ID for the specified symbol,dataType and time range combination
    path = "%s/futuresHistDataId" % S_URL_V1
    resultDownloadID = post(path, paramsToObtainDownloadID)
    print(f"download ID: {str(resultDownloadID.json())[7:-1]}, waiting for download link")
    # Replace the id (324225) with the result from "print(resultDownloadID.json())"
    paramsToObtainDownloadLink = {"downloadId": str(resultDownloadID.json())[7:-1],
               "timestamp": timestamp}
    #call the "get" function to obtain the download link for the spicified symbol,dataType and time range combination
    pathToObtainDownloadLink = "%s/downloadLink" % S_URL_V1
    returned_str = None
    timeout = 0
    delay = 30
    while returned_str == None or returned_str['link'][0:17] == "Link is preparing":
        resultToBeDownloaded = get(pathToObtainDownloadLink, paramsToObtainDownloadLink)
        returned_str = resultToBeDownloaded.json()
        timeout += delay
        if timeout > 3600:
            raise RuntimeError(f'requesting orderbook data from {start} to {end} timeout!')
        time.sleep(delay)
    print(returned_str)

def daterange(start_date, end_date):
    for n in range(int((end_date - start_date).days)):
        yield start_date + timedelta(n)

def get_trade_date(start, end):
    for date in daterange(start, end):
        url = f"https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-{str(date)}.zip"
        directory = f"../raw_data/BTCUSDT/BTCUSDT-trades"
        filename = f"{directory}/BTCUSDT-trades-{str(date)}.zip"

        urllib.request.urlretrieve(url, filename)
        with ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall(directory)
        os.remove(filename)


if __name__ == "__main__":
    get_data(str(date(2021, 1, 1)), str(date(2021, 1, 2)))
    # get_data(str(date(2021, 2, 1)), str(date(2021, 3, 1)))
    # get_data(str(date(2021, 3, 1)), str(date(2021, 4, 1)))
    # get_data(str(date(2021, 4, 1)), str(date(2021, 5, 1)))
    # get_data(str(date(2021, 5, 1)), str(date(2021, 6, 1)))
    # get_data(str(date(2021, 6, 1)), str(date(2021, 7, 1)))
    # get_data(str(date(2021, 7, 1)), str(date(2021, 8, 1)))
    # get_data(str(date(2021, 8, 1)), str(date(2021, 9, 1)))
    # get_data(str(date(2021, 9, 1)), str(date(2021, 10, 1)))
    # get_data(str(date(2021, 10, 1)), str(date(2021, 11, 1)))
    # get_data(str(date(2021, 11, 1)), str(date(2021, 12, 1)))
    # get_data(str(date(2021, 12, 1)), str(date(2022, 1, 1)))
    # get_trade_date(date(2021, 6, 21), date(2022, 1, 1))

"""
Output will be a link to download the specific data you requested with the specific parameters.
Sample output will be like the following: {'expirationTime': 1635825806, 'link': 'https://bin-prod-user-rebate-bucket.s3.amazonaws.com/future-data-download/XXX'
Copy the link to the browser and download the data. The link would expire after the expirationTime (usually 24 hours).
Or output will be a message reminding you to re-run the code and download the data hours later.
Sample output will be like the following: {'link': 'Link is preparing; please request later. Notice: when date range is very large (across months), we may need hours to generate.'}
"""