import socket
import json
import cv2
import base64
import numpy as np
import threading
import time
import os
import pygame 

# --- 配置参数 ---
HOST = '0.0.0.0'
PORT = 9999
ENABLE_ANIMATION = True 

# 视频与音频文件配置
MEDIA_CONFIG = {
    "VIDEO_DIR": "video",  # 视频文件夹名称
    "AUDIO_DIR": "audio",  # 音频文件夹名称
    "VIDEOS": {
        "IDLE_LIST": ["idle1.mp4", "idle2.mp4", "bear_pair.mp4"],
        "HAPPY": "bear_pair.mp4",
        "WAVE": "bear_wave.mp4",
        "HEART": "bear_heart.mp4",
        "CROWD": "qiang_crowd.mp4"
    },
    "AUDIOS": {
        "WAVE": "bear_wave_audio.mp3", 
        "CROWD": "qiang_crowd.mp3"     
    }
}

class MultiVideoAnimator:
    def __init__(self, config):
        self.idle_clips =[]    
        self.action_clips = {}  
        
        # 获取视频所在的文件夹路径
        video_dir = config.get("VIDEO_DIR", "")
        
        # 1. 加载待机视频
        for filename in config["VIDEOS"]["IDLE_LIST"]:
            # 动态拼接路径，比如: video/idle1.mp4
            path = os.path.join(video_dir, filename)
            if os.path.exists(path):
                self.idle_clips.append(self._load_single_video(path))
            else:
                print(f"⚠️ 警告: 找不到待机视频素材 -> {path}")
        
        # 2. 加载互动视频
        for state in["HAPPY", "WAVE", "HEART", "CROWD"]:
            filename = config["VIDEOS"].get(state)
            if filename:
                path = os.path.join(video_dir, filename)
                if os.path.exists(path):
                    self.action_clips[state] = self._load_single_video(path)
                else:
                    print(f"⚠️ 警告: 找不到互动视频素材 -> {path}")

        self.current_state = "IDLE"
        self.idle_idx = 0        
        self.frame_idx = 0
           
    def _load_single_video(self, path):
        cap = cv2.VideoCapture(path)
        frames =[]
        print(f"正在加载 {path} 并进行绿幕抠图...")
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            h, w = frame.shape[:2]
            target_h = 600 
            target_w = int(w * (target_h / h))
            frame = cv2.resize(frame, (target_w, target_h))

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_green = np.array([35, 43, 46])
            upper_green = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower_green, upper_green)
            mask_inv = cv2.bitwise_not(mask)

            bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = mask_inv 
            frames.append(bgra)
        cap.release()
        return frames

    def get_frame(self, ai_trigger, person_count):
        """
        根据算力盒传来的最终决策 (ai_trigger) 和人数 (person_count) 播放动画
        """
        new_state = "IDLE"
        
        # 1. 拥挤检测优先级最高
        if person_count >= 3:
            new_state = "CROWD"
        # 2. 直接使用算力盒的决策结果
        elif ai_trigger == "heart": 
            new_state = "HEART"
        elif ai_trigger == "wave": 
            new_state = "WAVE"
        elif ai_trigger in['happy', 'smile', 'joy', 'cheer']: 
            new_state = "HAPPY"

        state_just_changed = False

        if new_state != "IDLE":
            if self.current_state != new_state:
                self.current_state = new_state
                self.frame_idx = 0 
                state_just_changed = True 
            
            frames = self.action_clips.get(self.current_state)
            if not frames: return None, False
            
            # ================= 新增：循环播放声音逻辑 =================
            # 如果状态没变，但视频刚好播完了一整遍（准备从头循环），再次触发声音！
            if self.frame_idx > 0 and self.frame_idx % len(frames) == 0:
                state_just_changed = True
            # ==========================================================

            res_frame = frames[self.frame_idx % len(frames)]
            self.frame_idx += 1
            return res_frame, state_just_changed
        
        else:
            if self.current_state != "IDLE":
                self.current_state = "IDLE"
                self.frame_idx = 0

            if not self.idle_clips: return None, False
            current_idle_frames = self.idle_clips[self.idle_idx]
            
            if self.frame_idx >= len(current_idle_frames):
                self.idle_idx = (self.idle_idx + 1) % len(self.idle_clips)
                self.frame_idx = 0
                current_idle_frames = self.idle_clips[self.idle_idx]

            res_frame = current_idle_frames[self.frame_idx]
            self.frame_idx += 1
            return res_frame, state_just_changed

def overlay_transparent(background, overlay, x, y):
    if overlay is None: return background
    bg_h, bg_w = background.shape[:2]
    h, w = overlay.shape[:2]

    if h > bg_h:
        overlay = overlay[h-bg_h:, :, :] 
        h = bg_h
        y = 0
    if x + w > bg_w:
        w = bg_w - x
        overlay = overlay[:, :w, :]

    overlay_img = overlay[:, :, :3]
    mask = overlay[:, :, 3:] / 255.0
    background[y:y+h, x:x+w] = (1.0 - mask) * background[y:y+h, x:x+w] + mask * overlay_img
    return background

def recvall(sock, count):
    buf = b''
    while count:
        newbuf = sock.recv(count)
        if not newbuf: return None
        buf += newbuf
        count -= len(newbuf)
    return buf

# ================= 核心修改区：适配真实算力盒 JSON =================
shared_data = {"frame": None, "trigger": "none", "person_count": 0}

def receive_thread(conn):
    global shared_data
    try:
       while True:
            header = recvall(conn, 16)
            if not header: break
            msg_len = int(header.decode().strip())
            payload = recvall(conn, msg_len)
            if not payload: break
            data = json.loads(payload.decode())
            
            img_bytes = base64.b64decode(data['image_base64'])
            frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            
            # 1. 获取检测到的人数 (从 pose 模块的 summary 中获取最准)
            person_count = 0
            ai = data.get('ai_results', {})
            if 'pose' in ai and 'summary' in ai['pose']:
                person_count = ai['pose']['summary'].get('person', 0)
            
            # 2. 获取算力盒的最终决策 (DecisionStabilizer 的结果)
            trigger = "none"
            if 'decision' in ai:
                trigger = ai['decision'].get('trigger', 'none').lower()
            
            shared_data.update({
                "frame": frame,
                "trigger": trigger,
                "person_count": person_count
            })
    except Exception as e:
        print(f"接收线程退出: {e}")

# =================================================================

def play_audio(state):
    audio_dir = MEDIA_CONFIG.get("AUDIO_DIR", "")
    filename = MEDIA_CONFIG["AUDIOS"].get(state)
    
    if filename:
        # 动态拼接路径，比如: audio/bear_wave_audio.mp3
        audio_file = os.path.join(audio_dir, filename)
        if os.path.exists(audio_file):
            try:
                pygame.mixer.music.load(audio_file)
                pygame.mixer.music.play()
            except Exception as e:
                print(f"⚠️ 播放音频失败: {e}")
        else:
            print(f"⚠️ 警告: 找不到音频素材 -> {audio_file}")

def start_server():
    pygame.mixer.init()

    try:
        bear = MultiVideoAnimator(MEDIA_CONFIG)
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)
    print(f"✅ PC端启动！等待算力盒连接...")

    conn, addr = server_socket.accept()
    threading.Thread(target=receive_thread, args=(conn,), daemon=True).start()

    try:
        while True:
            if shared_data["frame"] is None:
                time.sleep(0.1)
                continue

            display_frame = shared_data["frame"].copy()
            
            if ENABLE_ANIMATION:
                trigger = shared_data["trigger"]
                pc = shared_data["person_count"]

                # 传入算力盒的决策和人数
                bear_frame, state_changed = bear.get_frame(trigger, pc)
                
                if state_changed:
                    print(f"🎬 触发新剧情: {bear.current_state}")
                    play_audio(bear.current_state)
                
                if bear_frame is not None:
                    h, w = bear_frame.shape[:2]
                    pos_y = max(0, display_frame.shape[0] - h)
                    pos_x = max(0, display_frame.shape[1] - w)
                    display_frame = overlay_transparent(display_frame, bear_frame, pos_x, pos_y)

            # 在左上角显示当前从算力盒接收到的状态
            cv2.putText(display_frame, f"Persons: {shared_data['person_count']} | AI Trigger: {shared_data['trigger']}", 
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("XiongDa Intelligent Interaction", display_frame)
            
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
    finally:
        server_socket.close()
        cv2.destroyAllWindows()
        pygame.mixer.quit()

if __name__ == '__main__':
    start_server()