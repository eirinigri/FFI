import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def create_presentation():
    prs = Presentation()

    # Title Slide
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]

    title.text = "Personality Prediction from Speech"
    subtitle.text = "Project Overview: Pipeline, Models, and Results\n[Generated Analysis]"

    # Slide 1: Introduction & Pipeline
    slide_layout = prs.slide_layouts[1] # Title and Content
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Introduction & Training Pipeline"
    
    content = slide.placeholders[1]
    content.text = "Goal: Predict Big-5 traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) from audio.\n"
    
    tf = content.text_frame
    p = tf.add_paragraph()
    p.text = "1. Feature Extraction:"
    p.font.bold = True
    p.level = 0
    p = tf.add_paragraph()
    p.text = "   - Input: Raw .wav files\n   - Tool: OpenSMILE (eGeMAPSv02)\n   - Output: 88 functional acoustic features"
    p.level = 1
    
    p = tf.add_paragraph()
    p.text = "2. Model Training:"
    p.font.bold = True
    p.level = 0
    p = tf.add_paragraph()
    p.text = "   - Algorithm: CatBoost Regressor (5 models)\n   - Metric: RMSE Loss, CCC Evaluation\n   - Validation: 5-Fold Cross-Validation"
    p.level = 1

    # Slide 2: Methodology - Why CatBoost?
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Methodology & Evaluation"
    
    content = slide.placeholders[1]
    content.text = "Why Gradient Boosting (CatBoost)?\n"
    tf = content.text_frame
    p = tf.add_paragraph()
    p.text = "- Robust to diverse feature scales (no normalization needed)."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "- Built-in overfitting control (Early Stopping)."
    p.level = 1
    
    p = tf.add_paragraph()
    p.text = "\nStrict Regression Approach:"
    p.font.bold = True
    p.level = 0
    p = tf.add_paragraph()
    p.text = "- Removed classification metrics to focus on correlation (CCC)."
    p.level = 1

    # Add Image: CV Results
    img_path = 'models/plots/cv_results.png'
    if os.path.exists(img_path):
        left = Inches(1)
        top = Inches(4.5)
        height = Inches(3)
        slide.shapes.add_picture(img_path, left, top, height=height)

    # Slide 3: Key Results
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    title.text = "Key Results (Validation Set)"
    
    content = slide.placeholders[1]
    content.text = "Average CCC: 0.426 (Competitive Baseline)\n"
    
    tf = content.text_frame
    p = tf.add_paragraph()
    p.text = "Performance Breakdown:"
    p.font.bold = True
    
    p = tf.add_paragraph()
    p.text = "- Best: Neuroticism (CCC: 0.475) - Strong acoustic cues."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "- Worst: Agreeableness (CCC: 0.315) - Hard to model from audio."
    p.level = 1

     # Add Image: Scatter Plot
    img_path = 'models/plots/scatter_all_traits.png'
    if os.path.exists(img_path):
        left = Inches(1)
        top = Inches(4.0)
        height = Inches(3.2)
        slide.shapes.add_picture(img_path, left, top, height=height)

    # Save
    prs.save('Project_Overview.pptx')
    print("Presentation saved as Project_Overview.pptx")

if __name__ == "__main__":
    create_presentation()
