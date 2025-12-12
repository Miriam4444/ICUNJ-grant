#This file is where im going to figure out what i actually need to be running
#Date: 12/11/2025
#link to the right github branch https://github.com/Miriam4444/ICUNJ-grant/tree/october-2025-updates
from audiofile import AudioFile as af
from audiofileprominence import AudioFileProminence as afp
from AudiofilesArray import AudiofilesArray
from DataAnalysis import DataAnalysis
from pathlib import Path
import os
from collections import Counter
import statistics as stat
import numpy as np
import matplotlib.pyplot as plt
import scipy as sci
import memspectrum

if __name__ == "__main__":
    #I know this print aggregate error is correct
    #afp.printAggregateError(directory= r"C:\Users\abeca\OneDrive\Desktop\ICUNJPaper\audiofiles", numberOfFundamentalsInWindow= 5, percentile= 80, SpecificType="1S16RC")

    #this is for printing the mag spec i tested it in testfilelist and it was printing the correct number of harmonics
    DirectoryName = Path(r"C:\Users\abeca\OneDrive\Desktop\ICUNJPaper\audiofiles")
    nameArray = AudiofilesArray(DirectoryName)
    namelist = nameArray.getSpecificType("1S16RC")

    #for printing the amount of files in nameList so I know how many graphs to analyze
    print("number of audiofiles of specified type in specified directory" , len(namelist))
    #for printing one magspec
    S = afp(namelist[0])

    #this magespec has no peaks so i can identify them myself
    S.graph_magspec()

    #this magspec has the peaks so i can compare
    S.graph_magspec_withWindowedPeaks(percentile=80, numberFundamentalsInWindow=5)




