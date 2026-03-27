import sys,time

from time import sleep
from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.firefox.options import Options
from io import BytesIO
import cv2 as cv

from PIL import Image
import numpy as np


import matplotlib.pyplot as plt
import cv2,os,signal,psutil

def genpov(povlist,driver,xres=200,yres=100):
    png=driver.get_screenshot_as_png()
    im = Image.open(BytesIO(png)).convert('RGB')
    #plt.imshow(im)
    #plt.show()
    im=cv.resize(np.asarray(im),(xres,yres))
    #plt.imshow(im)
    #plt.show()
    povlist.append(im)

def getpov(driver):    
    png=driver.get_screenshot_as_png()
    im = Image.open(BytesIO(png)).convert('RGB')
    #plt.imshow(im)
    #plt.show()
    im=cv.resize(np.asarray(im),(200,100))
    #plt.imshow(im)
    #plt.show()
    return im


# function to generate avi from povlist. May need to adjust the obslist in the future.
font                   = cv2.FONT_HERSHEY_SIMPLEX
bottomLeftCornerOfText = (10,30)
fontScale              = 1
fontColor              = (255,255,255)
thickness              = 1
lineType               = 2

def img2video(obslist,vname='video.avi'):
    #r,c,_=obslist[0]['pov'].shape
    ratio=obslist[0].shape[0]/obslist[0].shape[1]
    r=obslist[0].shape[0]
    c=int(round(r/ratio,0))
    
    # choose codec according to format needed
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video = cv2.VideoWriter(vname, fourcc, 20, (c, r))
    i=0
    for j in obslist:
        img = j
        img= cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img=cv2.resize(img,(c,r))
        img=cv2.putText(img,str(i),bottomLeftCornerOfText, font,fontScale,
                        fontColor,thickness,lineType)
        video.write(img)
        #time.sleep(.1)
        i=i+1

    cv2.destroyAllWindows()
    video.release()
    
import socket

def is_port_in_use(port):
    # Create a socket object
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        # Try to connect to the port
        sock.connect(('localhost', port))
        # Connection successful, port is in use
        return True
    except ConnectionRefusedError:
        # Connection failed, port is available
        return False
    finally:
        # Close the socket
        sock.close()


def find_process_id_using_port(port):
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            connections = proc.connections()
            for conn in connections:
                if conn.laddr.port == port:
                    return proc.pid
        except psutil.ZombieProcess:
            continue
        except psutil.AccessDenied:
            pass
    return None        
        
        
import threading

def is_function_running(func):
    for thread in threading.enumerate():
        if thread.getName() == func.__name__:
            return True
    return False



import os
import re

def extract_xx_from_filename(filename):
    pattern = r'RL_cpn(\d+)\.pt'
    match = re.match(pattern, filename)
    if match:
        return int(match.group(1))
    return None

def find_and_extract_xx():
    current_directory = os.getcwd()
    files_in_directory = os.listdir(current_directory)

    xx_values = []

    for filename in files_in_directory:
        if os.path.isfile(filename) and filename.startswith('RL_cpn') and filename.endswith('.pt'):
            xx_value = extract_xx_from_filename(filename)
            if xx_value is not None:
                xx_values.append(xx_value)

    return xx_values
