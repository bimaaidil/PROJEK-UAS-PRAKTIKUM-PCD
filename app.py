from flask import Flask, render_template, request
import cv2
import numpy as np
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fpdf import FPDF

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def generate_histogram(img_path, output_name):
    img = cv2.imread(img_path, 0)
    plt.figure(figsize=(5, 3))
    plt.hist(img.ravel(), 256, [0, 256], color='#4361ee') 
    plt.title('Distribusi Intensitas Piksel')
    plt.tight_layout()
    plt.savefig(os.path.join(app.config['UPLOAD_FOLDER'], output_name))
    plt.close()
    
    # Histogram Analysis
    mean_val = np.mean(img)
    max_val = np.max(img)
    min_val = np.min(img)
    
    desc = "Histogram menunjukkan distribusi intensitas piksel hasil deteksi tepi. "
    if mean_val < 50:
        desc += "Grafik condong ke kiri (gelap), menandakan mayoritas area adalah latar belakang (bukan tepi). "
    else:
        desc += "Grafik menyebar, menandakan banyak noise atau tekstur yang terdeteksi sebagai tepi. "
        
    desc += f"Rata-rata intensitas adalah {mean_val:.2f} dengan intensitas maksimum {max_val}. "
    
    if max_val > 200:
        desc += "Terdeteksi garis tepi yang tajam (kontras tinggi)."
    else:
        desc += "Garis tepi yang terdeteksi cenderung samar (kontras rendah)."
        
    return desc

def generate_pdf(original_path, result_path, hist_path, method, desc, hist_desc, output_name):
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Laporan Analisis Pengolahan Citra Digital", 0, 1, 'C')
    pdf.ln(5)
    
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Metode Deteksi: {method}", 0, 1, 'C')
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 10, desc, 0, 'C')
    pdf.ln(5)
    
    # Images
    pdf.set_font("Arial", 'B', 10)
    pdf.cell(95, 10, "Original Image", 0, 0, 'C')
    pdf.cell(95, 10, "Edge Detection Result", 0, 1, 'C')
    
    y_start = pdf.get_y()
    
    if os.path.exists(original_path):
        pdf.image(original_path, x=10, y=y_start, w=90)
        
    if os.path.exists(result_path):
        pdf.image(result_path, x=110, y=y_start, w=90)
        
    pdf.ln(75)

    # Histogram
    pdf.set_font("Arial", 'B', 10)
    pdf.cell(0, 10, "Histogram Distribusi Intensitas", 0, 1, 'C')
    if os.path.exists(hist_path):
        x_hist = (210 - 120) / 2
        pdf.image(hist_path, x=x_hist, w=120)
    
    pdf.ln(70)
    
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 5, f"Analisis Histogram: {hist_desc}", 0, 'C')
        
    pdf.output(os.path.join(app.config['UPLOAD_FOLDER'], output_name))

def apply_frei_chen(img):
    v1 = np.array([[1, np.sqrt(2), 1],
                   [0, 0, 0],
                   [-1, -np.sqrt(2), -1]]) / (2 + np.sqrt(2))
    v2 = np.array([[1, 0, -1],
                   [np.sqrt(2), 0, -np.sqrt(2)],
                   [1, 0, -1]]) / (2 + np.sqrt(2))

    img = img.astype(float)
    g1 = cv2.filter2D(img, -1, v1)
    g2 = cv2.filter2D(img, -1, v2)
    mag = np.sqrt(g1**2 + g2**2)
    return np.uint8(np.clip(mag, 0, 255))

@app.route('/', methods=['GET', 'POST'])
def index():
    data = None

    if request.method == 'POST':
        file = request.files.get('image')
        operation = request.form.get('operation')
        filename_orig = request.form.get('current_orig_name')
        ts = str(int(time.time()))
        source_path = None

        if file and file.filename != '':
            filename_orig = f"orig_{ts}_{file.filename}"
            source_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_orig)
            file.save(source_path)
        elif filename_orig:
            source_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_orig)

        if not source_path or not os.path.exists(source_path):
            return render_template('index.html', data=None)

        img = cv2.imread(source_path)
        h, w, _ = img.shape

        filename_ext = os.path.splitext(filename_orig)[1].lower()
        filename_display = filename_orig
        
        if filename_ext not in ['.jpg', '.jpeg', '.png', '.gif', '.webp']:
            filename_display = f"display_{ts}{os.path.splitext(filename_orig)[0]}.png"
            display_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_display)
            cv2.imwrite(display_path, img)
        
        pdf_source_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_display)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        if operation == 'sobel':
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            res_img = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
            method, desc = "Sobel", "Mendeteksi tepi dengan menonjolkan gradien vertikal dan horizontal."
        elif operation == 'roberts':
            kx = np.array([[1, 0], [0, -1]])
            ky = np.array([[0, 1], [-1, 0]])
            rx = cv2.filter2D(gray, cv2.CV_64F, kx)
            ry = cv2.filter2D(gray, cv2.CV_64F, ky)
            res_img = np.uint8(np.clip(np.sqrt(rx**2 + ry**2), 0, 255))
            method, desc = "Roberts", "Metode cepat dan efisien untuk mendeteksi tepi pada kemiringan 45 derajat."
        elif operation == 'prewitt':
            kx = np.array([[1, 1, 1],
                           [0, 0, 0],
                           [-1, -1, -1]])
            ky = np.array([[-1, 0, 1],
                           [-1, 0, 1],
                           [-1, 0, 1]])
            rx = cv2.filter2D(gray, cv2.CV_64F, kx)
            ry = cv2.filter2D(gray, cv2.CV_64F, ky)
            res_img = np.uint8(np.clip(np.sqrt(rx**2 + ry**2), 0, 255))
            method, desc = "Prewitt", "Mirip Sobel namun lebih sensitif terhadap perubahan intensitas garis lurus."
        elif operation == 'laplace':
            res_img = cv2.Laplacian(gray, cv2.CV_64F)
            res_img = np.uint8(np.absolute(res_img))
            method, desc = "Laplacian", "Mendeteksi tepi berdasarkan perubahan turunan orde kedua intensitas piksel."

        elif operation == 'frei_chen':
            res_img = apply_frei_chen(gray)
            method, desc = "Frei-Chen", "Metode deteksi tepi berbasis statistik yang lebih halus dan akurat."
        else:
            res_img = gray
            method, desc = "Gray", "Citra abu-abu"
        _, binary = cv2.threshold(res_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) > 10]
        contour_count = len(valid_contours)
        edge_pixels = cv2.countNonZero(binary)
        edge_density = round((edge_pixels / (h * w)) * 100, 2)

        filename_res = f"res_{ts}.png"
        res_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_res)
        cv2.imwrite(res_path, res_img)

        hist_name = f"hist_{ts}.png"
        hist_desc = generate_histogram(res_path, hist_name)

        pdf_name = f"report_{ts}.pdf"
        generate_pdf(pdf_source_path, res_path, os.path.join(app.config['UPLOAD_FOLDER'], hist_name), method, desc, hist_desc, pdf_name)
        

        data = {
            'original': filename_orig,
            'display_original': filename_display,
            'result': filename_res,
            'hist': hist_name,
            'pdf': pdf_name,
            'method': method,
            'desc': desc,
            'hist_desc': hist_desc,
            'resolution': f"{w}x{h} px",
            'obj_count': contour_count,
            'area': f"{edge_density}%"
        }

    return render_template('index.html', data=data)

if __name__ == '__main__':
    app.run(debug=True)