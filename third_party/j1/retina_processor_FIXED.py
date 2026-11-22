"""Retinal image preprocessor."""
import argparse
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageFile
import warnings
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings('ignore')

TARGET_SIZE = 1024
THRESH = 5
MARGIN = 5
SAFETY_PADDING = 10
GENERATE_MASK = True
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

GPU_AVAILABLE = False
cp = None
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print(f"GPU: {cp.cuda.Device().compute_capability}")
except:
    cp = np

class GPUAccelerator:
    def __init__(self):
        self.use_gpu = GPU_AVAILABLE
        self.xp = cp if GPU_AVAILABLE else np
    def to_gpu(self, array):
        return self.xp.asarray(array) if self.use_gpu else array
    def to_cpu(self, array):
        return cp.asnumpy(array) if self.use_gpu and isinstance(array, cp.ndarray) else array
    def sync(self):
        if self.use_gpu: cp.cuda.Stream.null.synchronize()

class ColorSpaceConverterGPU:
    def __init__(self, acc):
        self.acc = acc
        self.xp = acc.xp
    def srgb_to_linear(self, img):
        img_gpu = self.acc.to_gpu(img)
        img_float = img_gpu.astype(self.xp.float32) / 255.0
        linear = self.xp.where(img_float <= 0.04045, img_float / 12.92,
                               self.xp.power((img_float + 0.055) / 1.055, 2.4))
        return linear
    def linear_to_srgb(self, img_linear):
        img_linear = self.xp.clip(img_linear, 0.0, 1.0)
        srgb = self.xp.where(img_linear <= 0.0031308, img_linear * 12.92,
                             1.055 * self.xp.power(img_linear, 1/2.4) - 0.055)
        return self.acc.to_cpu((self.xp.clip(srgb, 0.0, 1.0) * 255).astype(self.xp.uint8))
    def rgb_to_luminance(self, img_linear):
        return self.xp.dot(img_linear, self.xp.array([0.2126, 0.7152, 0.0722], dtype=self.xp.float32))

class ImageAnalyzerGPU:
    def __init__(self, acc):
        self.acc = acc
        self.xp = acc.xp
        self.converter = ColorSpaceConverterGPU(acc)
    
    def analyze(self, img, mask=None):
        """Analyze image with optional mask to exclude background"""
        img_linear = self.converter.srgb_to_linear(img)
        luminance = self.converter.rgb_to_luminance(img_linear)
        lum_perceptual = self.xp.power(self.xp.clip(luminance, 0, 1), 1/2.2) * 255
        
        # Convert to CPU for masking operations
        lum_perceptual_cpu = self.acc.to_cpu(lum_perceptual)
        
        # Apply mask if provided to analyze only retina area
        if mask is not None:
            mask_bool = mask > THRESH
            if mask_bool.sum() > 0:
                lum_masked = lum_perceptual_cpu[mask_bool]
            else:
                lum_masked = lum_perceptual_cpu.flatten()
        else:
            lum_masked = lum_perceptual_cpu.flatten()
        
        stats = {
            'mean': float(np.mean(lum_masked)),
            'median': float(np.median(lum_masked)),
            'p1': float(np.percentile(lum_masked, 1)),
            'p5': float(np.percentile(lum_masked, 5)),
            'p10': float(np.percentile(lum_masked, 10)),
            'p25': float(np.percentile(lum_masked, 25)),
            'p50': float(np.percentile(lum_masked, 50)),
            'p75': float(np.percentile(lum_masked, 75)),
            'p90': float(np.percentile(lum_masked, 90)),
            'p99': float(np.percentile(lum_masked, 99))
        }
        stats['dynamic_range'] = stats['p99'] - stats['p1']
        return stats
    
    def classify_exposure(self, stats):
        """Classify exposure using P50 and P75 for more robust analysis"""
        # Use higher percentiles to avoid dark periphery bias
        avg = (stats['p50'] + stats['p75']) / 2
        if avg < 80: return 'very_dark'
        elif avg < 110: return 'dark'
        elif avg < 150: return 'normal'
        elif avg < 190: return 'bright'
        else: return 'very_bright'

class ParameterCalculatorGPU:
    def __init__(self, acc):
        self.acc = acc
        self.analyzer = ImageAnalyzerGPU(acc)
    
    def calculate(self, img, mask=None):
        """Calculate adjustment parameters with mask support"""
        stats = self.analyzer.analyze(img, mask)
        exp_class = self.analyzer.classify_exposure(stats)
        
        # Use P50 and P75 for more stable average
        avg = (stats['p50'] + stats['p75']) / 2
        
        # More conservative exposure adjustments for retina images
        if exp_class == 'very_dark':
            # Reduced from 5.0 to 2.5 max boost
            exp = np.clip(np.power(125 / max(stats['p75'], 1), 1.3), 1.0, 2.5)
        elif exp_class == 'dark':
            # Reduced from 3.5 to 2.0 max boost
            exp = np.clip(np.power(120 / max(avg, 1), 1.2), 1.0, 2.0)
        elif exp_class == 'normal':
            exp = np.clip(115 / max(avg, 1), 0.90, 1.25)
        elif exp_class == 'bright':
            exp = np.clip(110 / max(avg, 1), 0.75, 1.10)
        else:
            exp = np.clip(110 / max(avg, 1), 0.65, 1.00)
        
        dr = stats['dynamic_range']
        
        # Adjusted contrast and tone curve parameters
        if exp_class in ['very_dark', 'dark']:
            contrast = 1.3 if dr < 60 else (1.2 if dr < 100 else 1.1)
            highlights, shadows, whites, blacks = -10, 45, 15, -25
        elif exp_class == 'normal':
            contrast = 1.15 if dr < 80 else (1.1 if dr < 120 else 1.0)
            highlights, shadows, whites, blacks = -8, 20, 8, -20
        else:
            contrast = 1.1 if dr < 100 else 1.0
            highlights, shadows, whites, blacks = -20, 8, -3, -12
        
        return {
            'exposure': exp,
            'contrast': contrast,
            'highlights': highlights/100.0,
            'shadows': shadows/100.0,
            'whites': whites/100.0,
            'blacks': blacks/100.0,
            'clarity': 0.15,
            'vibrance': 0.10,
            'saturation': 0.03,
            'exp_class': exp_class,
            'stats': stats
        }

class ToneCurveGPU:
    def __init__(self, acc):
        self.acc = acc
        self.xp = acc.xp
    
    def apply(self, img_linear, params):
        """Apply tone curve adjustments"""
        img_adjusted = img_linear * params['exposure']
        
        lum = self.xp.dot(img_adjusted, self.xp.array([0.2126, 0.7152, 0.0722]))
        lum = self.xp.expand_dims(lum, axis=-1)
        
        mid = 0.5
        
        # Highlights adjustment
        highlights_curve = self.xp.where(
            lum > mid,
            lum + (1 - lum) * params['highlights'] * ((lum - mid) / (1 - mid)),
            lum
        )
        
        # Shadows adjustment
        shadows_curve = self.xp.where(
            highlights_curve < mid,
            highlights_curve + highlights_curve * params['shadows'] * (1 - highlights_curve / mid),
            highlights_curve
        )
        
        # Apply tone curve
        img_adjusted = img_adjusted * (shadows_curve / self.xp.maximum(lum, 1e-6))
        
        # Contrast adjustment
        mid_gray = self.xp.mean(img_adjusted)
        img_adjusted = (img_adjusted - mid_gray) * params['contrast'] + mid_gray
        
        return self.xp.clip(img_adjusted, 0, 1)

class RobustImageLoader:
    @staticmethod
    def load_image(img_path):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                img = Image.open(img_path)
                img.load()
                arr = np.array(img.convert('RGB'))
                if arr is not None and arr.size > 0: return arr
        except: pass
        try:
            arr = cv2.imread(str(img_path))
            if arr is not None and arr.size > 0: return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        except: pass
        try:
            with open(img_path, 'rb') as f:
                arr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            if arr is not None and arr.size > 0: return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        except: pass
        raise Exception("All loading methods failed")

class CombinedProcessor:
    def __init__(self):
        self.acc = GPUAccelerator()
        self.calculator = ParameterCalculatorGPU(self.acc)
        self.converter = ColorSpaceConverterGPU(self.acc)
        self.tone_curve = ToneCurveGPU(self.acc)
        self.loader = RobustImageLoader()
    
    def resize_and_crop(self, img_path):
        """Resize and crop with proper mask generation"""
        arr = self.loader.load_image(img_path)
        if arr is None or arr.size == 0:
            raise Exception("Empty image")
        
        H, W = arr.shape[:2]
        
        # Detect background color from edges
        edge_pixels = np.concatenate([
            arr[0, :].reshape(-1, 3),
            arr[-1, :].reshape(-1, 3),
            arr[:, 0].reshape(-1, 3),
            arr[:, -1].reshape(-1, 3)
        ])
        # Use solid black as background color for consistency
        bg_color = (0, 0, 0)
        
        # Create mask
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        _, mask_original = cv2.threshold(gray, THRESH, 255, cv2.THRESH_BINARY)
        
        # Find contours and crop
        cnts, _ = cv2.findContours(mask_original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if cnts:
            x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            x_new, y_new = max(0, x - MARGIN), max(0, y - MARGIN)
            x_end, y_end = min(arr.shape[1], x + w + MARGIN), min(arr.shape[0], y + h + MARGIN)
            arr = arr[y_new:y_end, x_new:x_end]
            mask_original = mask_original[y_new:y_end, x_new:x_end]
        
        # Add safety padding
        if SAFETY_PADDING > 0:
            H_crop, W_crop = arr.shape[:2]
            padded_canvas = np.full(
                (H_crop + 2*SAFETY_PADDING, W_crop + 2*SAFETY_PADDING, 3),
                bg_color, dtype=np.uint8
            )
            padded_canvas[SAFETY_PADDING:SAFETY_PADDING+H_crop, 
                         SAFETY_PADDING:SAFETY_PADDING+W_crop] = arr
            
            padded_mask = np.zeros(
                (H_crop + 2*SAFETY_PADDING, W_crop + 2*SAFETY_PADDING),
                dtype=np.uint8
            )
            padded_mask[SAFETY_PADDING:SAFETY_PADDING+H_crop, 
                       SAFETY_PADDING:SAFETY_PADDING+W_crop] = mask_original
            
            arr, mask_original = padded_canvas, padded_mask
        
        # Make square
        H, W = arr.shape[:2]
        S = max(H, W)
        canvas = np.full((S, S, 3), bg_color, dtype=np.uint8)
        mask_canvas = np.zeros((S, S), dtype=np.uint8)
        
        oy, ox = (S - H) // 2, (S - W) // 2
        canvas[oy:oy+H, ox:ox+W] = arr
        mask_canvas[oy:oy+H, ox:ox+W] = mask_original
        
        # Resize to target size
        sq = Image.fromarray(canvas)
        mask_sq = Image.fromarray(mask_canvas)
        
        if sq.size[0] != TARGET_SIZE:
            sq = sq.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
            mask_sq = mask_sq.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
        
        return np.array(sq), np.array(mask_sq)
    
    def lightroom_auto(self, img, mask):
        """Apply lightroom-style auto adjustments with mask"""
        params = self.calculator.calculate(img, mask)
        
        img_linear = self.converter.srgb_to_linear(img)
        img_adjusted = self.tone_curve.apply(img_linear, params)
        result = self.converter.linear_to_srgb(img_adjusted)
        self.acc.sync()
        
        return np.array(result) if not isinstance(result, np.ndarray) else result
    
    def process_image(self, img_path, out_path):
        """Process single image"""
        try:
            resized, mask = self.resize_and_crop(img_path)
            if resized is None or resized.size == 0:
                raise Exception("Resize failed")
            
            adjusted = self.lightroom_auto(resized, mask)
            if adjusted is None or adjusted.size == 0:
                raise Exception("Lightroom failed")
            
            if adjusted.dtype != np.uint8:
                adjusted = adjusted.astype(np.uint8)
            
            # Save output
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path_png = out_path.with_suffix('.png')
            success = cv2.imwrite(
                str(out_path_png),
                cv2.cvtColor(adjusted, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 9]
            )
            
            if not success or not out_path_png.exists():
                raise Exception("Save failed")
            
            # Save mask
            if GENERATE_MASK:
                mask_path = out_path.with_name(out_path.stem + '_mask.png')
                cv2.imwrite(str(mask_path), mask, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            
            # Return stats for summary
            params = self.calculator.calculate(resized, mask)
            return True, params['exp_class'], params['exposure']
            
        except Exception as e:
            tqdm.write(f"ERROR [{img_path.name}]: {str(e)}")
            return False, None, None

def main():
    parser = argparse.ArgumentParser(description="Preprocess retinal images into a standard square frame.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    print("\n" + "="*70)
    print("Retinal image preprocessor")
    print("="*70)
    print(f"Input  : {input_dir}")
    print(f"Output : {output_dir}")
    print(f"Size   : {TARGET_SIZE}x{TARGET_SIZE}, Margin: {MARGIN}, Padding: {SAFETY_PADDING}")
    print(f"Mask   : {'YES' if GENERATE_MASK else 'NO'}")
    print(f"GPU    : {'YES' if GPU_AVAILABLE else 'NO'}")
    print("="*70 + "\n")
    
    if not input_dir.exists():
        print(f"ERROR: {input_dir} not found")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = []
    for ext in EXTS:
        files.extend(input_dir.rglob(f"*{ext}"))
        files.extend(input_dir.rglob(f"*{ext.upper()}"))
    
    if not files:
        print("No images found!")
        return
    
    print(f"Found {len(files)} images\n")
    processor = CombinedProcessor()
    success = failed = 0
    failed_files = []
    
    # Statistics tracking
    exposure_stats = {
        'very_dark': [], 'dark': [], 'normal': [], 'bright': [], 'very_bright': []
    }
    
    with tqdm(total=len(files), desc="Processing", unit="img") as pbar:
        for img_path in files:
            result = processor.process_image(img_path, output_dir / img_path.relative_to(input_dir))
            if result[0]:  # Success
                success += 1
                if result[1] and result[2]:  # Has stats
                    exposure_stats[result[1]].append(result[2])
            else:
                failed += 1
                failed_files.append(img_path.name)
            pbar.update(1)
    
    print("\n" + "="*70)
    print(f"Complete! Success: {success}/{len(files)} ({success/len(files)*100:.1f}%)")
    print(f"Failed: {failed}/{len(files)} ({failed/len(files)*100:.1f}%)")
    print(f"Output: {output_dir}")
    
    # Show exposure statistics
    print("\n" + "-"*70)
    print("EXPOSURE STATISTICS:")
    print("-"*70)
    for exp_class in ['very_dark', 'dark', 'normal', 'bright', 'very_bright']:
        count = len(exposure_stats[exp_class])
        if count > 0:
            avg_boost = np.mean(exposure_stats[exp_class])
            min_boost = np.min(exposure_stats[exp_class])
            max_boost = np.max(exposure_stats[exp_class])
            print(f"  {exp_class.upper():12} : {count:4} images ({count/success*100:5.1f}%) "
                  f"| Avg boost: {avg_boost:.2f}x (range: {min_boost:.2f}x - {max_boost:.2f}x)")
    
    if failed_files:
        print("\n" + "-"*70)
        print(f"Failed files: {', '.join(failed_files[:5])}")
        if len(failed_files) > 5: print(f"... and {len(failed_files)-5} more")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
