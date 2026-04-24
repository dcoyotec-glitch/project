from cmu_graphics import *
import cv2
import os
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image
import numpy as np
import math
import pygame

def downloadModel():
    model_path = 'hand_landmarker.task'
    return model_path
def dist(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)
#Start of the use of AI. 
#Exempt code
def allDist(lm):
    scale = dist(lm[0], lm[9]) or 1
    return {
        'thumb_index_tip':   dist(lm[4], lm[8])  / scale,
        'thumb_middle_tip':  dist(lm[4], lm[12]) / scale,
        'thumb_ring_tip':    dist(lm[4], lm[16]) / scale,
        'thumb_pinky_tip':   dist(lm[4], lm[20]) / scale,
        'index_middle_tip':  dist(lm[8], lm[12]) / scale,
        'index_tip_mcp':     dist(lm[8], lm[5])  / scale,
        'index_pip_dip':     dist(lm[7], lm[8])  / scale,
        'middle_tip_mcp':    dist(lm[12], lm[9]) / scale,
        'ring_tip_mcp':      dist(lm[16], lm[13])/ scale,
        'pinky_tip_mcp':     dist(lm[20], lm[17])/ scale,
        'thumb_index_mcp':   dist(lm[4], lm[5])  / scale,
        'index_curl':        dist(lm[8], lm[5])  / scale,
        'middle_curl':       dist(lm[12], lm[9]) / scale,
        'ring_curl':         dist(lm[16], lm[13])/ scale,
        'pinky_curl':        dist(lm[20], lm[17])/ scale,
    }

#exmpt fingurestates
def fingerStates(lm):
    scale = dist(lm[0], lm[9]) or 1
    # use tip-to-pip distance to check if finger is STRAIGHT (extended)
    # a straight finger has tip far from pip's base
    thumb  = lm[4].x < lm[3].x
    index  = (lm[8].y < lm[6].y) and (dist(lm[8], lm[5]) / scale > 0.5)
    middle = (lm[12].y < lm[10].y) and (dist(lm[12], lm[9]) / scale > 0.5)
    ring   = (lm[16].y < lm[14].y) and (dist(lm[16], lm[13]) / scale > 0.5)
    pinky  = (lm[20].y < lm[18].y) and (dist(lm[20], lm[17]) / scale > 0.5)
    return [thumb, index, middle, ring, pinky]
#excempt isCurved
def isCurved(lm):
    # checks if fingers are bent/curved rather than straight
    # curved = tip is close to palm but NOT fully folded
    scale = dist(lm[0], lm[9]) or 1
    def curl(tip, mid, base):
        # angle-based: mid knuckle should be further from palm than tip
        return dist(tip, lm[0]) / scale < dist(mid, lm[0]) / scale * 1.1
    index_curved  = curl(lm[8], lm[7], lm[5])
    middle_curved = curl(lm[12], lm[11], lm[9])
    ring_curved   = curl(lm[16], lm[15], lm[13])
    pinky_curved  = curl(lm[20], lm[19], lm[17])
    return index_curved and middle_curved and ring_curved and pinky_curved
#exmpet function classifyASl
def classifyASL(lm):
    f = fingerStates(lm)
    d = allDist(lm)
    thumb, index, middle, ring, pinky = f

    fist        = not index and not middle and not ring and not pinky
    allUp       = index and middle and ring and pinky
    indexOnly   = index and not middle and not ring and not pinky
    pinkyOnly   = not index and not middle and not ring and pinky
    indexMiddle = index and middle and not ring and not pinky

    # ── Q: index and thumb both pointing downward ─────────────────────────────
    # index tip is BELOW its mcp (lm[8].y > lm[5].y), pointing down
    # don't rely on fingerStates since downward finger won't read as "up"
    if (not middle and not ring and not pinky
            and lm[8].y > lm[5].y + 0.1        # index tip clearly below mcp
            and abs(lm[8].x - lm[5].x) > 0.08  # some horizontal spread
            and d['thumb_index_tip'] > 0.5      # thumb not pinching index
            and d['thumb_middle_tip'] > 0.7):   # thumb not near middle
        return 'Q'
    if (isCurved(lm)
            and d['thumb_index_tip'] > 0.55
            and d['thumb_pinky_tip'] > 0.75
            and d['thumb_middle_tip'] > 0.55
            and abs(lm[8].x - lm[5].x) > 0.08   # fingers must be spread out
            and lm[4].x < lm[8].x):
        return 'C'


    # ── B: four fingers straight up, thumb tucked ─────────────────────────────
    if allUp and not thumb:
        return 'B'

    # ── W: index middle ring up, pinky down ──────────────────────────────────
    if index and middle and ring and not pinky:
        return 'W'

    # ── Y: thumb and pinky out ───────────────────────────────────────────────
    if pinky and thumb and not index and not middle and not ring:
        return 'Y'

    # ── I: pinky only ────────────────────────────────────────────────────────
    if pinkyOnly and not thumb:
        return 'I'

    # ── V / U / R: index and middle up ───────────────────────────────────────

    # ── K: index and middle up with thumb ────────────────────────────────────
    if indexMiddle and thumb:
        return 'K'

    # ── L: index up + thumb out ──────────────────────────────────────────────
    if indexOnly and thumb:
        return 'L'

    # ── D: index up, thumb touches middle ────────────────────────────────────
    if (not middle and not ring and not pinky
            and abs(lm[8].x - lm[5].x) > 0.12
            and d['thumb_middle_tip'] < 0.35
            and d['thumb_index_tip'] > 0.8):
        return 'P'
    if (indexOnly and not thumb
            and d['thumb_middle_tip'] < 0.35
            and lm[8].y < lm[5].y - 0.05):
        return 'D'


    # ── H: index and middle pointing horizontally sideways ───────────────────
    if (indexMiddle and not thumb
            and abs(lm[8].x - lm[5].x) > 0.15
            and abs(lm[8].y - lm[12].y) < 0.05):
        return 'H'
        # ── G: index pointing sideways, detected by horizontal spread alone ───────
    # don't rely on fingerStates since sideways finger won't read as "up"
    if (not middle and not ring and not pinky
            and abs(lm[8].x - lm[5].x) > 0.1        # index pointing sideways
            and abs(lm[8].y - lm[5].y) < 0.05        # index nearly horizontal
            and d['thumb_index_tip'] > 0.5):          # thumb far from index
        return 'G'

    # ── Q: index pointing down, thumb pointing down beside it ─────────────────
    # index below its mcp, thumb close to index
    # ── K: index and middle up, thumb close-ish to index ─────────────────────
    if (indexMiddle and not ring and not pinky
            and d['thumb_index_tip'] < 0.75
            and d['thumb_middle_tip'] > 0.7):
        return 'K'

    # ── V / U / R: index and middle up, thumb far from everything ────────────
    if (indexMiddle and not ring and not pinky
            and d['thumb_index_tip'] > 0.75
            and lm[8].y < lm[5].y - 0.05):
        sep = math.sqrt((lm[8].x - lm[12].x)**2 + (lm[8].y - lm[12].y)**2) / (dist(lm[0], lm[9]) or 1)
        if sep < 0.07:
            return 'R'
        elif sep < 0.4:
            return 'U'
        else:
            return 'V'

    # ── K: index and middle up with thumb ────────────────────────────────────
    if indexMiddle and thumb:
        return 'K'

    # ── L: index up + thumb out ──────────────────────────────────────────────
    if indexOnly and thumb:
        return 'L'

    # ── D: index up, thumb touches middle ────────────────────────────────────
    if indexOnly and not thumb and d['thumb_middle_tip'] < 0.35:
        return 'D'

    # ── X: index only, curled, no thumb, thumb close ─────────────────────────
    if indexOnly and not thumb and d['thumb_index_tip'] < 0.6:
        return 'X'

    # ── F: thumb and index pinch, others up ──────────────────────────────────
    if d['thumb_index_tip'] < 0.2 and middle and ring and pinky:
        return 'F'

    # ── O: tight pinch ───────────────────────────────────────────────────────
    if d['thumb_index_tip'] < 0.22 and not allUp:
        return 'O'

    if fist:
        ti = d['thumb_index_tip']
        tm = d['thumb_middle_tip']

        # E: isCurved=True, thumb tucked UNDER fingers, tip below finger tips
        if isCurved(lm) and lm[4].y > lm[8].y and ti < 0.5:
            return 'E'

        # N: isCurved=True, thumb over index+middle, thumb_middle ~0.4-0.5
        if isCurved(lm) and 0.35 < tm < 0.55 and ti > 0.55:
            return 'N'

        # M: isCurved=True, thumb over three fingers, thumb_middle ~0.55-0.75
        if isCurved(lm) and 0.55 < tm < 0.80 and ti > 0.55:
            return 'M'

        # T: thumb tucked between index and middle, tip touches index base
        if lm[4].y > lm[6].y and ti < 0.3:
            return 'S'

        # S: thumb over curled fingers, thumb_index ~0.35-0.55
        if (isCurved(lm)
                and abs(lm[8].x - lm[5].x) < 0.05   # fingers NOT spread
                and d['thumb_index_tip'] > 0.55):
            return 'A'

        # A: thumb beside index, most open fist
        return 'T'

    return '?'
#End of AI code 
#images were taken from a facebook post and the classroom was AI generated 
#Ai was used to debug for loadimage and initlizepictures
def loadImage(path, width, height):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img = img.resize((width, height), Image.LANCZOS)
    return img
def initalizepictures(app):
    app.classroom = loadImage('./images/classroom.png', 400, 400)
    app.letterA = loadImage('./images/letter A.jpg', 100, 100)
    app.letterB = loadImage('./images/letter B.jpg', 400, 400)
    app.letterC = loadImage('./images/letter C.jpg', 400, 400)
    app.letterD = loadImage('./images/letter D.jpg', 400, 400)
    app.letterE = loadImage('./images/letter E.jpg', 400, 400)
    app.letterF = loadImage('./images/letter F.jpg', 400, 400)
    app.letterG = loadImage('./images/letter G.jpg', 400, 400)
    app.letterH = loadImage('./images/letter H.jpg', 400, 400)
    app.letterI = loadImage('./images/letter I.jpg', 400, 400)
    app.letterJ = loadImage('./images/letter J.jpg', 400, 400)
    app.letterK = loadImage('./images/letter K.jpg', 400, 400)
    app.letterL = loadImage('./images/letter L.jpg', 400, 400)
    app.letterM = loadImage('./images/letter M.jpg', 400, 400)
    app.letterN = loadImage('./images/letter N.jpg', 400, 400)
    app.letterO = loadImage('./images/letter O.jpg', 400, 400)
    app.letterP = loadImage('./images/letter P.jpg', 400, 400)
    app.letterQ = loadImage('./images/letter Q.jpg', 400, 400)
    app.letterR = loadImage('./images/letter R.jpg', 400, 400)
    app.letterS = loadImage('./images/letter S.jpg', 400, 400)
    app.letterT = loadImage('./images/letter T.jpg', 400, 400)
    app.letterU = loadImage('./images/letter U.jpg', 400, 400)
    app.letterV = loadImage('./images/letter V.jpg', 400, 400)
    app.letterW = loadImage('./images/letter W.jpg', 400, 400)
    app.letterX = loadImage('./images/letter X.jpg', 400, 400)
    app.letterY = loadImage('./images/letter Y.jpg', 400, 400)
    app.letterZ = loadImage('./images/letter Z.jpg', 400, 400)

def initalizeHands(app):
    model_path = downloadModel()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2
    )
    app.hand_landmarker = vision.HandLandmarker.create_from_options(options)
    app.hand_landmarks_result = None
    

def detectHands(app):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.array(app.displayFrame))
    result = app.hand_landmarker.detect(mp_image)
def detectHands(app):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.array(app.displayFrame))
    result = app.hand_landmarker.detect(mp_image)
    if result.hand_landmarks:
        app.landmarks = result.hand_landmarks[0]
        detected = classifyASL(app.landmarks)

        if detected == app.pendingLetter:
            app.holdCount += 1
        else:
            app.pendingLetter = detected
            app.holdCount = 0

        if app.holdCount >= app.holdThreshold:
            app.currentLetter = app.pendingLetter
    else:
        app.landmarks = None
        app.pendingLetter = ''
        app.holdCount = 0
        app.currentLetter = ''

def startCamera(app):
    app.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    app.stepsPerSecond = 30

def getCameraFrame(app):
    ret, frame = app.cam.read()
    if not ret:
        raise Exception("Camera read failed")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = Image.fromarray(frame)
    return centerCrop(frame)

def centerCrop(frame):
    width, height = frame.size
    centerX = width // 2
    centerY = height // 2
    return frame.crop(
        (centerX - 200, centerY - 200, centerX + 200, centerY + 200)
    )
#Some of this code was used from the samples when installing cmu_graphics
def onAppStart(app):
    app.mode = 'running'
    app.frame = None
    app.displayFrame = None
    app.landmarks = None
    app.currentLetter = ''
    app.pendingLetter = ''      
    app.holdCount = 0          
    app.holdThreshold = 5    
    app.letter = 0
    app.selection = 'A'
    startCamera(app)
    initalizeHands(app)
    initalizepictures(app)
    pygame.mixer.init()
    pygame.mixer.music.load("atlasaudio-soft-509813.mp3")
    pygame.mixer.music.play(-1)
    app.alphabet = app.letterA
def onStep(app):
    if app.mode == 'running':
        app.frame = getCameraFrame(app)
        app.displayFrame = app.frame
        if app.frame is not None:
            detectHands(app)
def onKeyPress(app, key):
    if app.letter == 0 and (key == 'down' or key == 'left'):
        app.letter = 25
    elif app.letter == 25 and (key == 'up' or key == 'right'):
        app.letter = 0
    elif (key == 'up' or key == 'right'):
        app.letter += 1
    elif key == 'down' or key =='left':
        app.letter -= 1
    elif key.lower() == 'a':
        app.letter = 0
    elif key.lower() == 'b':
        app.letter = 1
    elif key.lower() == 'c':
        app.letter = 2
    elif key.lower() == 'd':
        app.letter = 3
    elif key.lower() == 'e':
        app.letter = 4
    elif key.lower() == 'f':
        app.letter = 5
    elif key.lower() == 'g':
        app.letter = 6
    elif key.lower() == 'h':
        app.letter = 7
    elif key.lower() == 'i':
        app.letter = 8
    elif key.lower() == 'j':
        app.letter = 9
    elif key.lower() == 'k':
        app.letter = 10
    elif key.lower() == 'l':
        app.letter = 11
    elif key.lower() == 'm':
        app.letter = 12
    elif key.lower() == 'n':
        app.letter = 13
    elif key.lower() == 'o':
        app.letter = 14
    elif key.lower() == 'p':
        app.letter = 15
    elif key.lower() == 'q':
        app.letter = 16
    elif key.lower() == 'r':
        app.letter = 17
    elif key.lower() == 's':
        app.letter = 18
    elif key.lower() == 't':
        app.letter = 19
    elif key.lower() == 'u':
        app.letter = 20
    elif key.lower() == 'v':
        app.letter = 21
    elif key.lower() == 'w':
        app.letter = 22
    elif key.lower() == 'x':
        app.letter = 23
    elif key.lower() == 'y':
        app.letter = 24
    elif key.lower() == 'z':
        app.letter = 25
    getLetterImage(app)
def getLetterImage(app):
    if app.letter == 0:
        app.alphabet = app.letterA
        app.selection = 'A'
    elif app.letter == 1:
        app.alphabet = app.letterB
        app.selection = 'B'
    elif app.letter == 2:
        app.alphabet = app.letterC
        app.selection = 'C'
    elif app.letter == 3:
        app.alphabet = app.letterD
        app.selection = 'D'
    elif app.letter == 4:
        app.alphabet = app.letterE
        app.selection = 'E'
    elif app.letter == 5:
        app.alphabet = app.letterF
        app.selection = 'F'
    elif app.letter == 6:
        app.alphabet = app.letterG
        app.selection = 'G'
    elif app.letter == 7:
        app.alphabet = app.letterH
        app.selection = 'H'
    elif app.letter == 8:
        app.alphabet = app.letterI
        app.selection = 'I'
    elif app.letter == 9:
        app.alphabet = app.letterJ
        app.selection = 'J'
    elif app.letter == 10:
        app.alphabet = app.letterK
        app.selection = 'K'
    elif app.letter == 11:
        app.alphabet = app.letterL
        app.selection = 'L'
    elif app.letter == 12:
        app.alphabet = app.letterM
        app.selection = 'M'
    elif app.letter == 13:
        app.alphabet = app.letterN
        app.selection = 'N'
    elif app.letter == 14:
        app.alphabet = app.letterO
        app.selection = 'O'
    elif app.letter == 15:
        app.alphabet = app.letterP
        app.selection = 'P'
    elif app.letter == 16:
        app.alphabet = app.letterQ
        app.selection = 'Q'
    elif app.letter == 17:
        app.alphabet = app.letterR
        app.selection = 'R'
    elif app.letter == 18:
        app.alphabet = app.letterS
        app.selection = 'S'
    elif app.letter == 19:
        app.alphabet = app.letterT
        app.selection = 'T'
    elif app.letter == 20:
        app.alphabet = app.letterU
        app.selection = 'U'
    elif app.letter == 21:
        app.alphabet = app.letterV
        app.selection = 'V'
    elif app.letter == 22:
        app.alphabet = app.letterW
        app.selection = 'W'
    elif app.letter == 23:
        app.alphabet = app.letterX
        app.selection = 'X'
    elif app.letter == 24:
        app.alphabet = app.letterY
        app.selection = 'Y'
    elif app.letter == 25:
        app.alphabet = app.letterZ
        app.selection = 'Z'
def redrawAll(app):
    if app.frame is not None:
        drawImage(CMUImage(app.frame), 0, 0)
    drawLine(400, 0, 400, 400, fill='black', lineWidth=2)
    drawImage(CMUImage(app.classroom), 400, 0)
    drawImage(CMUImage(app.alphabet), 500, 50, width=200, height=200)
    drawLabel(f'Letter: {app.selection}', 600, 260, fill = 'black', size = 26, bold = True, font = 'Georgia')
    drawLabel('Press a letter key (A-Z)', 600, 280, fill='black', size=10, bold=True, font = 'Georgia')
    drawLabel('or press left to move backwards', 600, 290, fill='black', size=10, bold=True, font = 'Georgia')
    drawLabel('or press right to move forwards', 600, 300, fill='black', size=10, bold=True, font = 'Georgia')
    drawLabel('ASL Learning Classroom', 600, 20, fill='black', size=30, bold=True, font = 'Georgia')
    drawLine(800, 0, 800, 400, fill='black', lineWidth=2)
    drawRect(800, 0, 400, 400, fill='black')
    drawLine(820, 55, 1180, 55, fill='grey', lineWidth=1)
    drawLabel('ASL Detector', 1000, 30, fill='white', size=18, bold=True)

    if app.currentLetter == 'I' and app.currentLetter != '?':
        drawLabel('I / J', 1000, 200, fill='lime', size=100, bold=True)
    elif app.currentLetter == 'X' and app.currentLetter != '?':
        drawLabel('X / Z', 1000, 200, fill='lime', size=100, bold=True)
    elif app.currentLetter and app.currentLetter != '?':
        drawLabel(app.currentLetter, 1000, 200, fill='lime', size=150, bold=True)
    elif app.currentLetter == '?':
        drawLabel('?', 1000, 200, fill='orange', size=150, bold=True)
        drawLabel('Sign not recognized', 1000, 320, fill='grey', size=14)
    else:
        drawLabel('No hand detected', 1000, 200, fill='grey', size=20)

    drawLabel('Show your hand to the camera', 1000, 370, fill='grey', size=13)

runApp(width=1200, height=400)