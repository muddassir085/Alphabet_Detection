import os
import re
import math
import time
import difflib
from collections import deque
import tkinter as tk
from PIL import Image, ImageTk
import cv2
# pyrefly: ignore[missing-import]
import mediapipe as mp
import numpy as np
import joblib

try:
    # pyrefly: ignore[missing-import]
    from spellchecker import SpellChecker
    SPELLCHECKER_AVAILABLE = True
except ImportError:
    SPELLCHECKER_AVAILABLE = False
    print("[WARNING] 'pyspellchecker' not installed. Run: pip install pyspellchecker")
    print("[INFO] Using built-in priority dictionary + difflib fallback for auto-correct.")

from feature_extractor import (
    draw_color_coded_hand,
    extract_hand_features,
    FINGER_NAMES
)

# 1. Load trained MLP model bundle
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_gesture_mlp.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}\n"
        "Please run 'python train_mlp.py' first to train and generate the model file."
    )

bundle = joblib.load(MODEL_PATH)
mlp_model = bundle["model"]
scaler = bundle["scaler"]
class_names = bundle["classes"]
print(f"[INFO] Loaded MLP model with {len(class_names)} classes: {class_names}")


# Priority conversational vocabulary for fast, high-accuracy sign language demos
PRIORITY_VOCAB = [
    "I", "A", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "GO", "HE", "HI", "IF",
    "IN", "IS", "IT", "ME", "MY", "NO", "OF", "OK", "ON", "OR", "SO", "TO", "UP",
    "US", "WE", "ALL", "AND", "ARE", "ASK", "BAD", "BIG", "BOY", "BUS", "BUT",
    "BUY", "CAN", "CAR", "CAT", "CRY", "CUP", "CUT", "DAD", "DAY", "DID", "DOG",
    "DRY", "EAT", "END", "EYE", "FAR", "FEW", "FLY", "FOR", "FUN", "GET", "GOD",
    "GOT", "GUY", "HAD", "HAS", "HER", "HIM", "HIS", "HOT", "HOW", "JOB", "KEY",
    "KID", "LAW", "LET", "LOW", "MAN", "MAY", "MOM", "NEW", "NOT", "NOW", "OLD",
    "ONE", "OUR", "OUT", "OWN", "PAY", "PUT", "RAN", "RED", "RUN", "SAD", "SAW",
    "SAY", "SEA", "SEE", "SET", "SHE", "SIT", "SIX", "SKY", "SON", "SUN", "TEA",
    "TEN", "THE", "TOO", "TOP", "TRY", "TWO", "USE", "WAR", "WAS", "WAY", "WHO",
    "WHY", "WIN", "YES", "YET", "YOU", "ABLE", "ALSO", "AWAY", "BACK", "BALL",
    "BANK", "BASE", "BEAR", "BEAT", "BEEN", "BELL", "BEST", "BILL", "BIRD",
    "BLUE", "BOAT", "BODY", "BOOK", "BORN", "BOTH", "BUSY", "CALL", "CAME",
    "CARE", "CASE", "CASH", "CITY", "CLUB", "COLD", "COME", "COOK", "COOL",
    "COPY", "CORN", "COST", "CUTE", "DARK", "DATA", "DATE", "CLAP", "DEAL",
    "DEAR", "DEEP", "DESK", "DOES", "DONE", "DOOR", "DOWN", "DRAW", "DROP",
    "EACH", "EAST", "EASY", "EDGE", "ELSE", "EVEN", "EVER", "FACE", "FACT",
    "FAIL", "FAIR", "FALL", "FARM", "FAST", "FEAR", "FEEL", "FEET", "FELL",
    "FELT", "FILE", "FILL", "FILM", "FIND", "FINE", "FIRE", "FISH", "FIVE",
    "FLAT", "FLOW", "FOOD", "FOOT", "FORM", "FOUR", "FREE", "FROM", "FULL",
    "GAME", "GAVE", "GIRL", "GIVE", "GLAD", "GOAL", "GOES", "GOLD", "GONE",
    "GOOD", "GRAY", "GREW", "GROW", "HAIR", "HALF", "HALL", "HAND", "HANG",
    "HARD", "HATE", "HAVE", "HEAD", "HEAR", "HEAT", "HELD", "HELL", "HELP",
    "HERE", "HIGH", "HILL", "HOLD", "HOLE", "HOME", "HOPE", "HOUR", "HUGE",
    "HURT", "IDEA", "INTO", "IRON", "ITEM", "JOIN", "JUMP", "JUST", "KEEP",
    "KEPT", "KICK", "KILL", "KIND", "KING", "KNEW", "KNOW", "LACK", "LADY",
    "LAID", "LAKE", "LAND", "LAST", "LATE", "LEAD", "LEFT", "LESS", "LIFE",
    "LIFT", "LIKE", "LINE", "LINK", "LIST", "LIVE", "LOAD", "LOAN", "LOCK",
    "LONG", "LOOK", "LORD", "LOSE", "LOSS", "LOST", "LOUD", "LOVE", "LUCK",
    "MADE", "MAIL", "MAIN", "MAKE", "MALE", "MANY", "MARK", "MASS", "MEAL",
    "MEAN", "MEAT", "MEET", "MIND", "MINE", "MISS", "MODE", "MOOD", "MOON",
    "MORE", "MOST", "MOVE", "MUCH", "MUST", "NAME", "NEAR", "NECK", "NEED",
    "NEWS", "NEXT", "NICE", "NINE", "NONE", "NOSE", "NOTE", "OKAY", "ONCE",
    "ONLY", "OPEN", "OVER", "PACE", "PACK", "PAGE", "PAID", "PAIN", "PAIR",
    "PALM", "PARK", "PART", "PASS", "PAST", "PATH", "PEAK", "PICK", "PINK",
    "PLAN", "PLAY", "PLOT", "PLUS", "POEM", "POET", "POLL", "POOL", "POOR",
    "PORT", "POST", "PULL", "PURE", "PUSH", "RACE", "RAIN", "RANK", "RARE",
    "RATE", "READ", "REAL", "REAR", "RELY", "RENT", "REST", "RICE", "RICH",
    "RIDE", "RING", "RISE", "RISK", "ROAD", "ROCK", "ROLE", "ROLL", "ROOF",
    "ROOM", "ROOT", "ROPE", "ROSE", "RULE", "RUSH", "SAFE", "SAID", "SAKE",
    "SALE", "SALT", "SAME", "SAND", "SAVE", "SEAT", "SEED", "SEEK", "SEEM",
    "SEEN", "SELF", "SELL", "SEND", "SENT", "SHIP", "SHOE", "SHOP", "SHOT",
    "SHOW", "SHUT", "SICK", "SIDE", "SIGN", "SING", "SINK", "SITE", "SIZE",
    "SKIN", "SLIP", "SLOW", "SNOW", "SOFT", "SOIL", "SOLD", "SOLE", "SOME",
    "SONG", "SOON", "SORT", "SOUL", "SPOT", "STAR", "STAY", "STEP", "STOP",
    "SUCH", "SUIT", "SURE", "TAKE", "TALE", "TALK", "TALL", "TANK", "TAPE",
    "TASK", "TEAM", "TEAR", "TELL", "TEND", "TERM", "TEST", "TEXT", "THAN",
    "THAT", "THEM", "THEN", "THEY", "THIN", "THIS", "THUS", "TILL", "TIME",
    "TINY", "TOLD", "TOLL", "TONE", "TOOK", "TOOL", "TOUR", "TOWN", "TREE",
    "TRIP", "TRUE", "TUNE", "TURN", "TWIN", "TYPE", "UNIT", "UPON", "USED",
    "USER", "VARY", "VAST", "VERY", "VIEW", "VOTE", "WAGE", "WAIT", "WAKE",
    "WALK", "WALL", "WANT", "WARM", "WARN", "WASH", "WAVE", "WEAK", "WEAR",
    "WEEK", "WELL", "WENT", "WERE", "WEST", "WHAT", "WHEN", "WHOM", "WIDE",
    "WIFE", "WILD", "WILL", "WIND", "WINE", "WING", "WIRE", "WISE", "WISH",
    "WITH", "WOOD", "WORD", "WORE", "WORK", "YARD", "YEAR", "YOUR", "ZERO",
    "ZONE", "ABOUT", "ABOVE", "AFTER", "AGAIN", "ALONE", "ALONG", "APPLE",
    "BEGIN", "BEING", "BELOW", "BLACK", "BREAD", "BREAK", "BRING", "BUILD",
    "CHAIR", "CHECK", "CHILD", "CLASS", "CLEAN", "CLEAR", "CLOCK", "CLOSE",
    "COLOR", "COULD", "COUNT", "CROSS", "DANCE", "DRINK", "DRIVE", "EARLY",
    "EARTH", "EIGHT", "ENJOY", "ENTER", "EVERY", "FIELD", "FIGHT", "FINAL",
    "FIRST", "FLOOR", "FOCUS", "FORCE", "FOUND", "FRESH", "FRONT", "FRUIT",
    "GLASS", "GREAT", "GREEN", "GROUP", "HAPPY", "HEART", "HEAVY", "HELLO",
    "HORSE", "HOTEL", "HOUSE", "HUMAN", "IMAGE", "INDEX", "JUICE", "LARGE",
    "LAUGH", "LEARN", "LEAVE", "LIGHT", "LOCAL", "LUNCH", "MAGIC", "MAJOR",
    "MARCH", "MATCH", "MAYBE", "MODEL", "MONEY", "MONTH", "MORNING", "MOUSE",
    "MOUTH", "MOVIE", "MUSIC", "NEVER", "NIGHT", "NOISE", "NORTH", "OCEAN",
    "OFFER", "OFTEN", "ORDER", "OTHER", "OWNER", "PAINT", "PAPER", "PARTY",
    "PEACE", "PHONE", "PHOTO", "PIECE", "PILOT", "PLACE", "PLANE", "PLANT",
    "PLATE", "POINT", "POWER", "PRESS", "PRICE", "PRIDE", "PRIZE", "PROVE",
    "QUEEN", "QUICK", "QUIET", "QUITE", "RADIO", "RAISE", "RANGE", "REACH",
    "READY", "REPLY", "RIGHT", "RIVER", "ROUND", "ROUTE", "SCENE", "SCORE",
    "SENSE", "SERVE", "SEVEN", "SHALL", "SHAPE", "SHARE", "SHARP", "SHEET",
    "SHIFT", "SHIRT", "SHOCK", "SHOOT", "SHORT", "SIGHT", "SINCE", "SKILL",
    "SLEEP", "SMALL", "SMILE", "FINAL", "SMOKE", "SOLID", "SOLVE", "SORRY",
    "SOUND", "SOUTH", "SPACE", "SPEAK", "SPEED", "SPEND", "SPORT", "STAFF",
    "STAGE", "STAND", "START", "STATE", "STEAM", "STEEL", "STICK", "STILL",
    "STOCK", "STONE", "STORE", "STORM", "STORY", "STUDY", "STYLE", "SUGAR",
    "SWEET", "TABLE", "TASTE", "TEACH", "THANK", "THANKS", "THEIR", "THERE",
    "THESE", "THICK", "THING", "THINK", "THIRD", "THOSE", "THREE", "THROW",
    "TIGER", "TODAY", "TOTAL", "TOUCH", "TOWER", "TRACK", "TRADE", "TRAIN",
    "TREAT", "TREND", "TRIAL", "LOCATE", "TRUCK", ",TRUST", "TRUTH", "TWICE",
    "UNDER", "UNION", "UNTIL", "UPPER", "USUAL", "VALUE", "VIDEO", "VISIT",
    "VOICE", "WATER", "WATCH", "WHERE", "WHICH", "WHILE", "WHITE", "WHOLE",
    "WOMAN", "WORLD", "WORRY", "WORSE", "WORST", "WORTH", "WOULD", "WRITE",
    "WRONG", "YOUTH", "FRIEND", "PLEASE", "SCHOOL", "SYSTEM", "PYTHON",
    "WELCOME", "PROJECT", "TEACHER", "STUDENT", "COLLEGE"
]
PRIORITY_SET = set(PRIORITY_VOCAB)


class HybridAutoCorrector:
    """
    Hybrid Auto-Correct Engine designed for Sign Language Finger-Spelling:
      1. If the word is already a valid priority/dictionary word, keeps it as-is.
      2. Collapses accidental 3+ repeated letters from holding a sign too long (e.g. 'HELLLO' -> 'HELLO', 'HIII' -> 'HI').
      3. Checks if collapsing double letters (e.g. 'HEELO' -> 'HELO' -> 'HELLO') matches a priority word.
      4. Uses Priority Vocabulary + pyspellchecker (Levenshtein distance) + difflib to find the closest real word.
    """
    def __init__(self):
        self.spell = SpellChecker(distance=2) if SPELLCHECKER_AVAILABLE else None

    def correct_word(self, word):
        raw = word.strip().upper()
        if len(raw) <= 1:
            return raw

        # 1. Already a known priority word
        if raw in PRIORITY_SET:
            return raw

        # 2. Collapse 3+ consecutive identical letters down to 2 or 1 (e.g. "HELLLO" -> "HELLO", "HIII" -> "HI")
        collapsed_two = re.sub(r"(.)\1{2,}", r"\1\1", raw)
        if collapsed_two in PRIORITY_SET:
            return collapsed_two

        collapsed_one = re.sub(r"(.)\1+", r"\1", raw)
        if collapsed_one in PRIORITY_SET:
            return collapsed_one

        # 3. Check if raw word is already valid in pyspellchecker's English dictionary
        if self.spell is not None:
            if raw.lower() in self.spell:
                return raw
            if collapsed_two.lower() in self.spell:
                return collapsed_two
            if collapsed_one.lower() in self.spell:
                return collapsed_one

        # 4. Priority Vocabulary Fuzzy Match (favors common everyday words first)
        priority_matches = difflib.get_close_matches(raw, PRIORITY_VOCAB, n=1, cutoff=0.72)
        if priority_matches:
            return priority_matches[0]

        priority_matches_collapsed = difflib.get_close_matches(collapsed_one, PRIORITY_VOCAB, n=1, cutoff=0.75)
        if priority_matches_collapsed:
            return priority_matches_collapsed[0]

        # 5. Full English Dictionary SpellChecker (word-frequency + Levenshtein distance)
        if self.spell is not None:
            suggestion = self.spell.correction(raw.lower())
            if suggestion:
                return suggestion.upper()

        return raw


class SignSentenceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language Sentence Builder with Auto-Correct (MLP)")
        self.root.configure(bg="#1E1E2E")
        self.root.resizable(False, False)

        # Initialize Hybrid Auto-Corrector
        self.corrector = HybridAutoCorrector()

        # Capture & Sentence state
        self.is_capturing = False
        self.capture_interval = 3.0  # Capture every 3.0 seconds
        self.last_capture_time = 0.0
        self.sentence = ""
        self.current_pred_label = None
        self.current_confidence = 0.0
        self.hand_detected = False

        # Smooth probabilities over last 5 frames
        self.pred_history = deque(maxlen=5)

        # Crop settings (matching training)
        self.offset = 20
        self.img_size = 300

        # Initialize Webcam & MediaPipe Hands
        self.cap = cv2.VideoCapture(0)
        self.mp_hands = mp.solutions.hands
        self.detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Start frame update loop
        self.update_frame()

    def _build_ui(self):
        # Title Header
        header = tk.Label(
            self.root,
            text="Live Sign Language to Sentence Builder (Auto-Correct Enabled)",
            font=("Segoe UI", 16, "bold"),
            fg="#FFFFFF",
            bg="#1E1E2E",
            pady=8
        )
        header.pack(fill=tk.X)

        # Video + Skeleton Preview Frame
        video_frame = tk.Frame(self.root, bg="#1E1E2E", padx=12, pady=4)
        video_frame.pack()

        # Left: Live Webcam Feed (640x480)
        self.video_label = tk.Label(
            video_frame,
            bg="#000000",
            bd=2,
            relief=tk.SUNKEN
        )
        self.video_label.grid(row=0, column=0, padx=(0, 10))

        # Right Panel: 300x300 Skeleton Preview + Live Detection Info
        side_panel = tk.Frame(video_frame, bg="#28283D", padx=10, pady=10, bd=1, relief=tk.RIDGE)
        side_panel.grid(row=0, column=1, sticky="ns")

        tk.Label(
            side_panel,
            text="Extracted Skeleton (300x300)",
            font=("Segoe UI", 11, "bold"),
            fg="#CDD6F4",
            bg="#28283D"
        ).pack(pady=(0, 6))

        self.skeleton_label = tk.Label(
            side_panel,
            bg="#FFFFFF",
            width=240,
            height=240,
            bd=1,
            relief=tk.SOLID
        )
        self.skeleton_label.pack(pady=4)

        # Current Live Sign Display
        self.live_sign_var = tk.StringVar(value="Current Sign: None")
        tk.Label(
            side_panel,
            textvariable=self.live_sign_var,
            font=("Segoe UI", 14, "bold"),
            fg="#A6E3A1",
            bg="#28283D",
            pady=6
        ).pack()

        # Countdown Timer Status Label
        self.timer_var = tk.StringVar(value="Status: Paused (Click Start)")
        self.timer_label = tk.Label(
            side_panel,
            textvariable=self.timer_var,
            font=("Segoe UI", 11, "bold"),
            fg="#F9E2AF",
            bg="#28283D",
            pady=4
        )
        self.timer_label.pack()

        # Visual Progress Bar Canvas for the 3-second timer
        self.progress_canvas = tk.Canvas(
            side_panel,
            width=220,
            height=18,
            bg="#181825",
            highlightthickness=1,
            highlightbackground="#45475A"
        )
        self.progress_canvas.pack(pady=6)
        self.progress_rect = self.progress_canvas.create_rectangle(
            0, 0, 0, 18,
            fill="#89B4FA",
            width=0
        )

        # Last Action Feedback
        self.last_action_var = tk.StringVar(value="Last Added: -")
        tk.Label(
            side_panel,
            textvariable=self.last_action_var,
            font=("Segoe UI", 10),
            fg="#BAC2DE",
            bg="#28283D",
            pady=3
        ).pack()

        # Auto-Correct Live Status Feedback
        self.autocorrect_var = tk.StringVar(value="Auto-Correct: Ready")
        tk.Label(
            side_panel,
            textvariable=self.autocorrect_var,
            font=("Segoe UI", 10, "bold"),
            fg="#89DCEB",
            bg="#28283D",
            pady=4
        ).pack()

        # Sentence Display Box
        sentence_frame = tk.Frame(self.root, bg="#1E1E2E", padx=14, pady=8)
        sentence_frame.pack(fill=tk.X)

        tk.Label(
            sentence_frame,
            text="Constructed Sentence:",
            font=("Segoe UI", 11, "bold"),
            fg="#CDD6F4",
            bg="#1E1E2E",
            anchor="w"
        ).pack(fill=tk.X)

        self.sentence_var = tk.StringVar(value="")
        self.sentence_display = tk.Label(
            sentence_frame,
            textvariable=self.sentence_var,
            font=("Consolas", 18, "bold"),
            fg="#1E1E2E",
            bg="#F5E0DC",
            anchor="w",
            padx=12,
            pady=10,
            bd=2,
            relief=tk.SUNKEN,
            wraplength=860,
            justify=tk.LEFT
        )
        self.sentence_display.pack(fill=tk.X, pady=(4, 0))

        # Control Buttons Frame (Start, Stop, and Clear)
        btn_frame = tk.Frame(self.root, bg="#1E1E2E", pady=12)
        btn_frame.pack()

        self.start_btn = tk.Button(
            btn_frame,
            text="▶  START",
            font=("Segoe UI", 13, "bold"),
            fg="#11111B",
            bg="#A6E3A1",
            activebackground="#94E2D5",
            width=14,
            pady=6,
            cursor="hand2",
            command=self.start_capture
        )
        self.start_btn.grid(row=0, column=0, padx=12)

        self.stop_btn = tk.Button(
            btn_frame,
            text="■  STOP",
            font=("Segoe UI", 13, "bold"),
            fg="#FFFFFF",
            bg="#F38BA8",
            activebackground="#EBA0AC",
            width=14,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
            command=self.stop_capture
        )
        self.stop_btn.grid(row=0, column=1, padx=12)

        self.clear_btn = tk.Button(
            btn_frame,
            text="✖  CLEAR",
            font=("Segoe UI", 13, "bold"),
            fg="#11111B",
            bg="#FAB387",
            activebackground="#F9E2AF",
            width=14,
            pady=6,
            cursor="hand2",
            command=self.clear_sentence
        )
        self.clear_btn.grid(row=0, column=2, padx=12)

    def _autocorrect_last_word_in_sentence(self):
        """
        Extracts the last completed word in self.sentence, runs the hybrid auto-corrector,
        and updates self.sentence in place.
        """
        stripped = self.sentence.rstrip(" ")
        if not stripped:
            return

        # Split into preceding text and the last word
        if " " in stripped:
            prefix, last_word = stripped.rsplit(" ", 1)
            prefix += " "
        else:
            prefix, last_word = "", stripped

        corrected_word = self.corrector.correct_word(last_word)
        trailing_space = " " if self.sentence.endswith(" ") else ""
        self.sentence = prefix + corrected_word + trailing_space

        if corrected_word != last_word:
            self.autocorrect_var.set(f"Auto-Correct: '{last_word}' -> '{corrected_word}'")
        else:
            self.autocorrect_var.set(f"Word Verified: '{corrected_word}'")

    def start_capture(self):
        self.is_capturing = True
        self.last_capture_time = time.time()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.timer_var.set(f"Capturing in: {self.capture_interval:.1f}s")

    def stop_capture(self):
        self.is_capturing = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.timer_var.set("Status: Stopped / Paused")
        self.progress_canvas.coords(self.progress_rect, 0, 0, 0, 18)

        # Also auto-correct the final word when STOP is clicked
        if len(self.sentence.strip()) > 0:
            self._autocorrect_last_word_in_sentence()
            self.sentence_var.set(self.sentence)

    def clear_sentence(self):
        self.sentence = ""
        self.sentence_var.set("")
        self.last_action_var.set("Last Added: [Cleared Sentence]")
        self.autocorrect_var.set("Auto-Correct: Ready")
        if self.is_capturing:
            self.last_capture_time = time.time()

    def _process_timer_tick(self):
        """Called every frame when is_capturing is True to manage the 3-second capture cycle."""
        now = time.time()
        elapsed = now - self.last_capture_time
        remaining = max(0.0, self.capture_interval - elapsed)

        # Update visual progress bar (width 0 to 220)
        progress_ratio = min(1.0, elapsed / self.capture_interval)
        bar_width = int(220 * progress_ratio)
        self.progress_canvas.coords(self.progress_rect, 0, 0, bar_width, 18)
        self.timer_var.set(f"Next Capture: {remaining:.1f}s")

        # Trigger capture every 3.0 seconds
        if elapsed >= self.capture_interval:
            self.last_capture_time = now

            if self.hand_detected and self.current_pred_label is not None:
                # Add predicted alphabet (allows double letters when held across two 3s intervals)
                self.sentence += self.current_pred_label
                self.last_action_var.set(
                    f"Last Added: '{self.current_pred_label}' ({self.current_confidence:.0f}%)"
                )
            else:
                # No hand detected -> Word boundary! Auto-correct the just-finished word and add space
                if len(self.sentence) > 0 and not self.sentence.endswith(" "):
                    self.sentence += " "
                    self._autocorrect_last_word_in_sentence()
                    self.last_action_var.set("Last Added: [SPACE] (Word Corrected)")
                else:
                    self.last_action_var.set("Waiting for hand...")

            # Show sentence with a trailing cursor '_' so spaces are clearly visible
            self.sentence_var.set(self.sentence + "_")

    def update_frame(self):
        success, img = self.cap.read()
        if success:
            imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.detector.process(imgRGB)

            imgWhite = np.ones((self.img_size, self.img_size, 3), np.uint8) * 255
            self.hand_detected = False
            self.current_pred_label = None
            self.current_confidence = 0.0

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    h, w, c = img.shape
                    imgSkeleton = np.ones((h, w, c), np.uint8) * 255

                    xList, yList, points = [], [], []
                    for lm in hand_landmarks.landmark:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        xList.append(cx)
                        yList.append(cy)
                        points.append((cx, cy))

                    x, y = min(xList), min(yList)
                    x2, y2 = max(xList), max(yList)

                    x1 = max(0, x - self.offset)
                    y1 = max(0, y - self.offset)
                    x2 = min(w, x2 + self.offset)
                    y2 = min(h, y2 + self.offset)

                    draw_color_coded_hand(img, points)
                    draw_color_coded_hand(imgSkeleton, points)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)

                    imgCrop = imgSkeleton[y1:y2, x1:x2]
                    if imgCrop.size > 0 and imgCrop.shape[0] > 0 and imgCrop.shape[1] > 0:
                        aspectRatio = imgCrop.shape[0] / imgCrop.shape[1]
                        if aspectRatio > 1:
                            k = self.img_size / imgCrop.shape[0]
                            wCal = min(self.img_size, math.ceil(k * imgCrop.shape[1]))
                            imgResize = cv2.resize(imgCrop, (wCal, self.img_size))
                            wGap = (self.img_size - wCal) // 2
                            imgWhite[:, wGap:wGap + wCal] = imgResize
                        else:
                            k = self.img_size / imgCrop.shape[1]
                            hCal = min(self.img_size, math.ceil(k * imgCrop.shape[0]))
                            imgResize = cv2.resize(imgCrop, (self.img_size, hCal))
                            hGap = (self.img_size - hCal) // 2
                            imgWhite[hGap:hGap + hCal, :] = imgResize

                        features, summary = extract_hand_features(imgWhite, return_summary=True)
                        if features is not None and summary is not None:
                            features_scaled = scaler.transform(features.reshape(1, -1))
                            probs = mlp_model.predict_proba(features_scaled)[0]
                            self.pred_history.append(probs)

                            avg_probs = np.mean(self.pred_history, axis=0)
                            best_idx = int(np.argmax(avg_probs))
                            self.current_pred_label = str(class_names[best_idx])
                            self.current_confidence = float(avg_probs[best_idx] * 100.0)
                            self.hand_detected = True

                            # Draw prediction label above hand box
                            banner_y = max(35, y1 - 12)
                            cv2.rectangle(
                                img,
                                (x1, banner_y - 32),
                                (x1 + 220, banner_y + 6),
                                (255, 0, 255),
                                cv2.FILLED
                            )
                            cv2.putText(
                                img,
                                f"Sign: {self.current_pred_label} ({self.current_confidence:.1f}%)",
                                (x1 + 8, banner_y - 6),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.75,
                                (255, 255, 255),
                                2
                            )

            if not self.hand_detected:
                self.pred_history.clear()
                self.live_sign_var.set("Current Sign: [No Hand -> Space]")
            else:
                self.live_sign_var.set(
                    f"Current Sign: {self.current_pred_label} ({self.current_confidence:.1f}%)"
                )

            # Update 3-second sentence capture timer if running
            if self.is_capturing:
                self._process_timer_tick()

            # Convert webcam frame for Tkinter display (640x480)
            img_display = cv2.resize(img, (640, 480))
            img_rgb = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
            img_tk = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.video_label.imgtk = img_tk
            self.video_label.configure(image=img_tk)

            # Convert 300x300 skeleton preview for Tkinter side panel (240x240)
            skel_display = cv2.resize(imgWhite, (240, 240))
            skel_rgb = cv2.cvtColor(skel_display, cv2.COLOR_BGR2RGB)
            skel_tk = ImageTk.PhotoImage(image=Image.fromarray(skel_rgb))
            self.skeleton_label.imgtk = skel_tk
            self.skeleton_label.configure(image=skel_tk)

        # Schedule next frame update in 15ms (~60 FPS UI responsiveness)
        self.root.after(15, self.update_frame)

    def on_close(self):
        self.is_capturing = False
        if self.cap.isOpened():
            self.cap.release()
        self.detector.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignSentenceApp(root)
    root.mainloop()