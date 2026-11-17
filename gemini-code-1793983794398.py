from typing import Dict, Tuple, Optional
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import recall_score, f1_score, classification_report, confusion_matrix
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

class Config:
    CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    NUM_CLASSES = len(CLASS_NAMES)
    HIGH_RISK_INDICES = [0, 1, 2, 4]  # ACK, BCC, MEL, SCC (Malignant / Pre-malignant)
    BENIGN_INDICES = [3, 5]           # NEV, SEK (Benign)

    BACKBONE = "convnext_tiny"
    IMAGE_SIZE = 224
    BATCH_SIZE = 16
    EPOCHS = 15
    LR = 1e-4
    WEIGHT_DECAY = 1e-2
    FOCAL_GAMMA = 2.0
    HIGH_RISK_LOSS_BOOST = 2.5

    MIN_BLUR_LAPLACIAN_VAR = 65.0
    MIN_BRIGHTNESS = 35.0
    MAX_BRIGHTNESS = 235.0
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SkinImagePreprocessor:
    @staticmethod
    def check_image_quality(img_rgb: np.ndarray) -> Tuple[bool, str]:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < Config.MIN_BLUR_LAPLACIAN_VAR:
            return False, f"Image too blurry (Focus Score: {laplacian_var:.1f}). Hold steady and refocus."

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        v_channel = hsv[:, :, 2]
        mean_v = float(np.mean(v_channel))
        glare_ratio = float(np.mean(v_channel > 250))

        if mean_v < Config.MIN_BRIGHTNESS:
            return False, "Image underexposed (too dark). Use brighter natural or indoor lighting."
        if mean_v > Config.MAX_BRIGHTNESS or glare_ratio > 0.15:
            return False, "Excessive flash glare detected. Turn off flash and use indirect lighting."
        return True, "Quality check passed."

    @staticmethod
    def remove_hair_dullrazor(img_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(blackhat, 12, 255, cv2.THRESH_BINARY)
        return cv2.inpaint(img_rgb, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    @staticmethod
    def shades_of_gray_color_constancy(img_rgb: np.ndarray, power: int = 6) -> np.ndarray:
        img_float = img_rgb.astype(np.float32)
        norm_vec = np.power(np.mean(np.power(img_float, power), axis=(0, 1)), 1.0 / power)
        norm_vec = np.maximum(norm_vec, 1e-6)
        scale = np.sqrt(np.sum(np.square(norm_vec))) / np.sqrt(3.0)
        corrected = img_float * (scale / norm_vec)
        return np.clip(corrected, 0, 255).astype(np.uint8)

    @classmethod
    def preprocess(cls, img_rgb: np.ndarray) -> np.ndarray:
        return cls.shades_of_gray_color_constancy(cls.remove_hair_dullrazor(img_rgb))


def get_transforms(image_size: int = 224) -> Tuple[A.Compose, A.Compose]:
    train_tfms = A.Compose([
        A.Resize(image_size, image_size),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-30, 30), p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_tfms = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_tfms, val_tfms


class SkinLesionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Optional[A.Compose] = None, apply_cv_prep: bool = True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.apply_cv_prep = apply_cv_prep

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.df.loc[idx, "image_path"]
        label = int(self.df.loc[idx, "label_idx"])
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.apply_cv_prep:
            img_rgb = SkinImagePreprocessor.preprocess(img_rgb)
        if self.transform:
            tensor_img = self.transform(image=img_rgb)["image"]
        else:
            tensor_img = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        return tensor_img, label


class SensitivityFocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha[targets]
        return (alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss).mean()


class SkinScreeningModel(nn.Module):
    def __init__(self, backbone_name: str = Config.BACKBONE, num_classes: int = Config.NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=num_classes, drop_rate=0.3)
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def calibrated_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return F.softmax(logits / torch.clamp(self.temperature, min=0.05), dim=-1)

    def calibrate_temperature(self, val_loader: DataLoader, device: torch.device) -> float:
        self.eval()
        logits_list, labels_list = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                logits_list.append(self.forward(images.to(device)).cpu())
                labels_list.append(targets)
        all_logits = torch.cat(logits_list).to(device)
        all_labels = torch.cat(labels_list).to(device)

        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def eval_step():
            optimizer.zero_grad()
            loss = nll_criterion(all_logits / torch.clamp(self.temperature, min=0.05), all_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        return float(self.temperature.item())


class ClinicalTriageEngine:
    def __init__(self, model: SkinScreeningModel, val_transform: A.Compose):
        self.model = model.to(Config.DEVICE).eval()
        self.transform = val_transform

    @staticmethod
    def compute_normalized_entropy(probs: np.ndarray) -> float:
        probs_clipped = np.clip(probs, 1e-8, 1.0)
        return float(-np.sum(probs_clipped * np.log(probs_clipped)) / np.log(len(probs)))

    def generate_gradcam(self, input_tensor: torch.Tensor, original_rgb: np.ndarray, target_layer) -> np.ndarray:
        cam = GradCAM(model=self.model.backbone, target_layers=[target_layer])
        grayscale_cam = cam(input_tensor=input_tensor)[0, :]
        resized_rgb = cv2.resize(original_rgb, (Config.IMAGE_SIZE, Config.IMAGE_SIZE)).astype(np.float32) / 255.0
        return show_cam_on_image(resized_rgb, grayscale_cam, use_rgb=True)

    def screen_lesion(self, img_rgb: np.ndarray, symptoms: Dict[str, bool]) -> Dict[str, object]:
        passed_qc, qc_msg = SkinImagePreprocessor.check_image_quality(img_rgb)
        if not passed_qc:
            return {
                "triage_tier": "⚪ INCONCLUSIVE / RETAKE REQUIRED",
                "urgency_window": "Immediate Retake",
                "predicted_category": "N/A",
                "confidence": 0.0,
                "high_risk_cumulative_prob": 0.0,
                "uncertainty_entropy": 1.0,
                "guidance": qc_msg,
            }

        clean_rgb = SkinImagePreprocessor.preprocess(img_rgb)
        tensor_img = self.transform(image=clean_rgb)["image"].unsqueeze(0).to(Config.DEVICE)
        with torch.no_grad():
            probs = self.model.calibrated_probabilities(tensor_img).cpu().numpy()[0]

        top_idx = int(np.argmax(probs))
        top_class = Config.CLASS_NAMES[top_idx]
        top_conf = float(probs[top_idx])
        norm_entropy = self.compute_normalized_entropy(probs)
        high_risk_cum_prob = float(np.sum([probs[i] for i in Config.HIGH_RISK_INDICES]))

        if symptoms.get("fever_or_pus", False) or symptoms.get("rapid_spreading_warmth", False):
            tier = "🔴 URGENT MEDICAL EVALUATION"
            window = "Within 24–48 Hours"
            guidance = "Systemic or acute infection signs detected. Seek prompt in-person medical evaluation."
        elif top_idx in Config.HIGH_RISK_INDICES or high_risk_cum_prob >= 0.25 or symptoms.get("abcde_evolution", False):
            tier = "🟠 PRIORITY DERMATOLOGIST EVALUATION"
            window = "Within 1–2 Weeks"
            guidance = (
                f"Elevated atypical/malignant risk (Cumulative High-Risk: {high_risk_cum_prob*100:.1f}%, "
                f"Top Match: {top_class} at {top_conf*100:.1f}%) or evolving symptoms. Schedule a dermoscopy exam."
            )
        elif top_conf < 0.55 or norm_entropy > 0.78:
            tier = "⚪ INCONCLUSIVE — CONSULT IF PERSISTENT"
            window = "Retake Photo or Routine GP Visit"
            guidance = f"Ambiguous visual features (Confidence: {top_conf*100:.1f}%, Entropy: {norm_entropy:.2f}). Consult a doctor if persistent."
        elif symptoms.get("persists_over_3_weeks", False):
            tier = "🟡 ROUTINE DERMATOLOGY / GP CONSULTATION"
            window = "Within 2–4 Weeks"
            guidance = f"Matches {top_class} ({top_conf*100:.1f}%), but persistence > 3 weeks warrants a routine clinical check."
        else:
            tier = "🟢 LOW CURRENT RISK — SELF-MONITOR"
            window = "Re-scan in 30 Days"
            guidance = f"Consistent with benign {top_class} ({top_conf*100:.1f}%) with no red flags. Monitor monthly for changes."

        return {
            "triage_tier": tier,
            "urgency_window": window,
            "predicted_category": top_class,
            "confidence": round(top_conf * 100, 2),
            "high_risk_cumulative_prob": round(high_risk_cum_prob * 100, 2),
            "uncertainty_entropy": round(norm_entropy, 3),
            "guidance": guidance,
            "all_class_probabilities": {Config.CLASS_NAMES[i]: f"{probs[i]*100:.1f}%" for i in range(Config.NUM_CLASSES)}
        }

print("✅ Core pipeline classes loaded successfully.")