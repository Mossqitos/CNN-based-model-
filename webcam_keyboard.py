import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image
import time

# ─── Model ──────────────────────────────────────────────────────
class ASLCNN(nn.Module):
    def __init__(self, num_classes=36):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2,2))
        self.block2 = nn.Sequential(nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2,2))
        self.block3 = nn.Sequential(nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d(2,2))
        self.block4 = nn.Sequential(nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(),nn.MaxPool2d(2,2))
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(nn.Flatten(),nn.Linear(256,256),nn.ReLU(),nn.Dropout(0.5),nn.Linear(256,36))
    def forward(self,x):
        x=self.block1(x);x=self.block2(x);x=self.block3(x);x=self.block4(x)
        return self.classifier(self.global_avg_pool(x))

CLASSES    = [chr(i) for i in range(ord('A'),ord('Z')+1)] + [str(i) for i in range(10)]
CHECKPOINT = r'D:\CEDT\3.2\Digi_Image\project\checkpoints\asl_cnn_final.pt'
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model      = ASLCNN().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device)['model_state_dict'])
model.eval()
print(f"Model loaded | Device: {device}")

transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ─── Config ─────────────────────────────────────────────────────
HOLD_SEC    = 1.5
CONF_THRESH = 0.80
CAM_W, CAM_H = 960, 720
PANEL_W      = 400
WIN_H        = CAM_H
ROI_SIZE     = 320
ROI_X        = (CAM_W - ROI_SIZE) // 2
ROI_Y        = (CAM_H - ROI_SIZE) // 2

C_PANEL  = (28,28,35);  C_ACCENT  = (0,200,120); C_ACCENT2 = (80,160,255)
C_WARN   = (0,165,255); C_WHITE   = (240,240,240); C_GRAY   = (120,120,130)
C_IDLE   = (60,60,70);  C_READY   = (0,200,120);  C_LOCK   = (80,160,255)

# ─── Skin Detection ─────────────────────────────────────────────
def get_hand_crop(roi_bgr):
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask  = cv2.inRange(ycrcb, (0,133,77), (255,173,127))
    mask  = cv2.GaussianBlur(mask, (5,5), 0)
    _, mask = cv2.threshold(mask, 60, 255, cv2.THRESH_BINARY)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return roi_bgr, mask, False

    c    = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 3000:
        return roi_bgr, mask, False

    x,y,w,h = cv2.boundingRect(c)
    pad=20
    x1=max(0,x-pad); y1=max(0,y-pad)
    x2=min(roi_bgr.shape[1],x+w+pad); y2=min(roi_bgr.shape[0],y+h+pad)
    crop = roi_bgr[y1:y2, x1:x2]

    sz  = max(crop.shape[:2])
    out = np.ones((sz,sz,3), dtype=np.uint8)*255
    dy  = (sz-crop.shape[0])//2; dx=(sz-crop.shape[1])//2
    out[dy:dy+crop.shape[0], dx:dx+crop.shape[1]] = crop
    return out, mask, True

def predict(crop):
    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    inp = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(inp), dim=1)
        conf, idx = probs.max(1)
    return CLASSES[idx.item()], conf.item()

def draw_rounded_rect(img, pt1, pt2, color, radius=12):
    x1,y1=pt1; x2,y2=pt2
    cv2.rectangle(img,(x1+radius,y1),(x2-radius,y2),color,-1)
    cv2.rectangle(img,(x1,y1+radius),(x2,y2-radius),color,-1)
    for cx,cy in [(x1+radius,y1+radius),(x2-radius,y1+radius),
                  (x1+radius,y2-radius),(x2-radius,y2-radius)]:
        cv2.circle(img,(cx,cy),radius,color,-1)

def draw_panel(panel, pred, conf, hold_prog, typed, hand_found):
    panel[:] = C_PANEL
    pw = PANEL_W

    cv2.putText(panel,"ASL",(20,48),cv2.FONT_HERSHEY_SIMPLEX,1.4,C_ACCENT,3)
    cv2.putText(panel,"Keyboard",(20,80),cv2.FONT_HERSHEY_SIMPLEX,0.8,C_GRAY,1)
    sc = C_ACCENT if hand_found else C_WARN
    cv2.circle(panel,(pw-30,48),8,sc,-1)
    cv2.putText(panel,"Hand Detected" if hand_found else "No Hand",
                (pw-135,52),cv2.FONT_HERSHEY_SIMPLEX,0.42,sc,1)
    cv2.line(panel,(20,92),(pw-20,92),(50,50,60),1)

    cy = 110
    draw_rounded_rect(panel,(15,cy),(pw-15,cy+160),(38,38,50))
    cv2.putText(panel,"DETECTED",(30,cy+28),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_GRAY,1)
    color = C_ACCENT if (hand_found and conf>=CONF_THRESH) else (C_WARN if hand_found else C_IDLE)
    cv2.putText(panel, pred if hand_found else "-",(30,cy+110),
                cv2.FONT_HERSHEY_DUPLEX,4.5,color,6)

    bx,by=30,cy+128; bw=pw-60
    cv2.rectangle(panel,(bx,by),(bx+bw,by+8),(55,55,65),-1)
    if hand_found:
        bf=int(bw*conf)
        cv2.rectangle(panel,(bx,by),(bx+bf,by+8),C_ACCENT if conf>=CONF_THRESH else C_WARN,-1)
    cv2.putText(panel,f"{conf*100:.1f}%",(bx+bw-55,by-4),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_GRAY,1)

    hy=cy+185
    cv2.putText(panel,"HOLD TO TYPE",(30,hy),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_GRAY,1)
    hy+=14
    cv2.rectangle(panel,(30,hy),(pw-30,hy+14),(45,45,55),-1)
    fw=int((pw-60)*hold_prog)
    if fw>0:
        cv2.rectangle(panel,(30,hy),(30+fw,hy+14),C_ACCENT2 if hold_prog<1 else C_ACCENT,-1)
    for i in range(5):
        dx=30+int((pw-60)*(i+1)/5)
        cv2.circle(panel,(dx,hy+7),3,C_ACCENT if hold_prog>=(i+1)/5 else (55,55,65),-1)

    ty=hy+50
    cv2.putText(panel,"TEXT OUTPUT",(30,ty),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_GRAY,1)
    ty+=10
    draw_rounded_rect(panel,(15,ty),(pw-15,WIN_H-130),(38,38,50))
    words=typed; lines=[]
    while len(words)>18: lines.append(words[:18]); words=words[18:]
    lines.append(words+"|"); lines=lines[-6:]
    for i,line in enumerate(lines):
        ly=ty+35+i*32
        if ly<WIN_H-140:
            cv2.putText(panel,line,(28,ly),cv2.FONT_HERSHEY_SIMPLEX,0.7,C_WHITE,1)

    cty=WIN_H-115
    cv2.line(panel,(20,cty),(pw-20,cty),(50,50,60),1); cty+=20
    for label,key in [("SPACE","space"),("BKSP","delete"),("ESC","quit"),("C","clear")]:
        cv2.putText(panel,f"[{label}]",(28,cty),cv2.FONT_HERSHEY_SIMPLEX,0.42,C_ACCENT2,1)
        cv2.putText(panel,key,(90,cty),cv2.FONT_HERSHEY_SIMPLEX,0.42,C_GRAY,1)
        cty+=22

# ─── Main ───────────────────────────────────────────────────────
typed_text=last_char=""; last_time=just_typed_time=0
hold_progress=0.0; just_typed=False; pred="-"; conf=0.0

cap=cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,CAM_H)
cv2.namedWindow("ASL Keyboard",cv2.WINDOW_NORMAL)
cv2.setWindowProperty("ASL Keyboard",cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)

print("Starting... ESC to quit")

while True:
    ret,frame=cap.read()
    if not ret: break
    frame=cv2.flip(frame,1)
    frame=cv2.resize(frame,(CAM_W,CAM_H))

    roi=frame[ROI_Y:ROI_Y+ROI_SIZE, ROI_X:ROI_X+ROI_SIZE].copy()
    crop,mask,hand_found=get_hand_crop(roi)

    if hand_found:
        pred,conf=predict(crop)
    else:
        conf=0.0

    now=time.time()
    if hand_found and conf>=CONF_THRESH and pred==last_char:
        elapsed=now-last_time; hold_progress=min(elapsed/HOLD_SEC,1.0)
        if elapsed>=HOLD_SEC and last_time<now-0.1:
            typed_text+=pred; just_typed=True; just_typed_time=now; last_time=now+999
    else:
        last_char=pred; last_time=now; hold_progress=0.0
    if just_typed and now-just_typed_time>0.3: just_typed=False

    # dim outside ROI
    dim=frame.astype(np.float32)
    dark=np.full_like(dim,0.35)
    dark[ROI_Y:ROI_Y+ROI_SIZE,ROI_X:ROI_X+ROI_SIZE]=1.0
    frame=(dim*dark).clip(0,255).astype(np.uint8)

    # green skin overlay
    mask_color=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
    mask_color[:,:,0]=0; mask_color[:,:,2]=0
    frame[ROI_Y:ROI_Y+ROI_SIZE,ROI_X:ROI_X+ROI_SIZE]=cv2.addWeighted(
        frame[ROI_Y:ROI_Y+ROI_SIZE,ROI_X:ROI_X+ROI_SIZE],0.8,mask_color,0.3,0)

    rc=C_LOCK if just_typed else (C_READY if (hand_found and conf>=CONF_THRESH) else C_IDLE)
    cv2.rectangle(frame,(ROI_X,ROI_Y),(ROI_X+ROI_SIZE,ROI_Y+ROI_SIZE),rc,2)
    L=25
    for sx,sy,dx,dy in [(ROI_X,ROI_Y,1,1),(ROI_X+ROI_SIZE,ROI_Y,-1,1),
                         (ROI_X,ROI_Y+ROI_SIZE,1,-1),(ROI_X+ROI_SIZE,ROI_Y+ROI_SIZE,-1,-1)]:
        cv2.line(frame,(sx,sy),(sx+dx*L,sy),rc,3)
        cv2.line(frame,(sx,sy),(sx,sy+dy*L),rc,3)
    cv2.putText(frame,"Place hand here",(ROI_X,ROI_Y-12),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,rc,1)

    panel=np.zeros((WIN_H,PANEL_W,3),dtype=np.uint8)
    draw_panel(panel,pred,conf,hold_progress,typed_text,hand_found)
    div=np.full((WIN_H,2,3),(50,50,60),dtype=np.uint8)
    canvas=np.hstack([frame,div,panel])
    cv2.imshow("ASL Keyboard",canvas)

    key=cv2.waitKey(1)&0xFF
    if key==27: break
    elif key==32: typed_text+=" "
    elif key==8:  typed_text=typed_text[:-1]
    elif key in (ord('c'),ord('C')): typed_text=""

cap.release()
cv2.destroyAllWindows()
print("Final text:",typed_text)