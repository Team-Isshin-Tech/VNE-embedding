#!/usr/bin/env python3
"""
Generate a comprehensive PDF report with question analysis details.
"""
import numpy as np
import pickle
import os
import sys
from collections import defaultdict
import logging

# Add the local modules to path
sys.path.append(os.path.join(os.getcwd(), 'semantic_uncertainty'))
from uncertainty.utils import utils

# For PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
except ImportError:
    print("❌ ReportLab not installed. Install with: pip install reportlab")
    sys.exit(1)

def load_results_and_generations(uncertainty_file='uncertainty_measures.pkl', generations_file=None):
    """Load uncertainty measures and optionally generated answers."""
    
    # Load uncertainty measures
    if not os.path.exists(uncertainty_file):
        raise FileNotFoundError(f"Uncertainty measures file not found: {uncertainty_file}")
    
    with open(uncertainty_file, 'rb') as f:
        uncertainty_data = pickle.load(f)
    
    # Load generated answers if available
    generations_data = {}
    if generations_file and os.path.exists(generations_file):
        with open(generations_file, 'rb') as f:
            generations_data = pickle.load(f)
        print(f"✓ Loaded generations from: {generations_file}")
    else:
        print("ℹ️ No generations file found, using data from uncertainty file only")
    
    return uncertainty_data, generations_data

def create_question_report_data(uncertainty_data, generations_data):
    """Extract and organize data for each question."""
    
    questions_data = []
    
    # Get the questions and responses - try multiple possible sources
    questions = uncertainty_data.get('questions_detailed', []) or generations_data.get('questions', [])
    responses = uncertainty_data.get('responses_detailed', []) or generations_data.get('responses', [])
    
    # Get uncertainty measures
    uncertainty_measures = uncertainty_data.get('uncertainty_measures', {})
    
    # Get the scores for each question
    embedding_se = uncertainty_measures.get('embedding_SE', [])
    deberta_se = uncertainty_measures.get('deberta_SE', [])
    embedding_silhouette_se = uncertainty_measures.get('embedding_silhouttee_SE', [])
    avg_silhouette = uncertainty_measures.get('avg_silhouette_score', [])
    
    # Get von Neumann entropy graph info (contains pairwise DeBERTa scores)
    von_neumann_graph_info = uncertainty_data.get('von_neumann_graph_info', [])
    
    # Get semantic IDs
    embedding_semantic_ids = uncertainty_data.get('embedding_semantic_ids', [])
    deberta_semantic_ids = uncertainty_data.get('deberta_semantic_ids', [])
    
    num_questions = len(questions)

    # Try to locate per-question processing_info saved in the uncertainty_data.
    # Different pipeline runs may store this under different keys; try common candidates
    processing_infos = None
    candidate_keys = [
        'per_question_processing_info', 'per_question_infos', 'processing_infos',
        'per_question_processing', 'per_question_processing_infos', 'processing_info_list',
        'per_question_processing_info_list', 'per_question_processing_info'
    ]
    for key in candidate_keys:
        val = uncertainty_data.get(key)
        if isinstance(val, list) and len(val) == num_questions and all(isinstance(x, dict) for x in val):
            # heuristic: check for kmedoids keys in at least one entry
            if any(('kmedoids_n_iter' in x or 'kmedoids_iter_per_k' in x) for x in val):
                processing_infos = val
                break

    # Fallback: scan through values in uncertainty_data to find a matching list
    if processing_infos is None:
        for v in uncertainty_data.values():
            if isinstance(v, list) and len(v) == num_questions and all(isinstance(x, dict) for x in v):
                if any(('kmedoids_n_iter' in x or 'kmedoids_iter_per_k' in x) for x in v):
                    processing_infos = v
                    break

    # If still None, create placeholder list of None
    if processing_infos is None:
        processing_infos = [None] * num_questions
    
    for i in range(num_questions):
        question_data = {
            'question_id': i + 1,
            'question': questions[i] if i < len(questions) else "Question not available",
            'low_temp_answer': "Low temp answer not available",  # We'll try to extract this
            'high_temp_answers': responses[i] if i < len(responses) else [],
            'embedding_semantic_ids': embedding_semantic_ids[i] if i < len(embedding_semantic_ids) else "Not available",
            'deberta_semantic_ids': deberta_semantic_ids[i] if i < len(deberta_semantic_ids) else "Not available",
            'embedding_se': embedding_se[i] if i < len(embedding_se) else np.nan,
            'deberta_se': deberta_se[i] if i < len(deberta_se) else np.nan,
            'embedding_silhouette_se': embedding_silhouette_se[i] if i < len(embedding_silhouette_se) else np.nan,
            'avg_silhouette_score': avg_silhouette[i] if i < len(avg_silhouette) else np.nan,
            'pairwise_deberta_scores': None
        }
        
        # Extract pairwise DeBERTa scores if available
        if i < len(von_neumann_graph_info) and isinstance(von_neumann_graph_info[i], dict):
            pairwise_scores = von_neumann_graph_info[i].get('pairwise_deberta_scores', [])
            if pairwise_scores:
                question_data['pairwise_deberta_scores'] = pairwise_scores
        
        # Try to get low temperature answer (usually the first response)
        if question_data['high_temp_answers']:
            question_data['low_temp_answer'] = question_data['high_temp_answers'][0]

        # Attach iteration diagnostics from processing_infos if present
        pinfo = processing_infos[i] if i < len(processing_infos) else None
        if isinstance(pinfo, dict):
            question_data['kmeans_n_iter'] = pinfo.get('kmeans_n_iter')
            question_data['kmeans_max_iter'] = pinfo.get('kmeans_max_iter')
            question_data['kmeans_iter_per_k'] = pinfo.get('kmeans_iter_per_k')
        else:
            question_data['kmeans_n_iter'] = None
            question_data['kmeans_max_iter'] = None
            question_data['kmeans_iter_per_k'] = None

        questions_data.append(question_data)
    
    return questions_data

def create_pdf_styles():
    """Create custom styles for the PDF."""
    styles = getSampleStyleSheet()
    
    # Custom styles
    styles.add(ParagraphStyle(
        name='CustomTitle',
        parent=styles['Title'],
        fontSize=16,
        spaceAfter=20,
        alignment=TA_CENTER
    ))
    
    styles.add(ParagraphStyle(
        name='QuestionTitle',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=10,
        textColor=colors.darkblue
    ))
    
    styles.add(ParagraphStyle(
        name='SectionHeader',
        parent=styles['Heading3'],
        fontSize=12,
        spaceAfter=8,
        textColor=colors.darkgreen
    ))
    
    styles.add(ParagraphStyle(
        name='Answer',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        leftIndent=20,
        alignment=TA_JUSTIFY
    ))
    
    styles.add(ParagraphStyle(
        name='MetricValue',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.blue
    ))
    
    return styles

def format_semantic_ids(ids):
    """Format semantic IDs for display."""
    if isinstance(ids, (list, np.ndarray)):
        return f"[{', '.join(map(str, ids))}]"
    else:
        return str(ids)

def format_score(score):
    """Format scores for display."""
    if isinstance(score, (int, float)) and not np.isnan(score):
        return f"{score:.4f}"
    else:
        return "N/A"

def create_question_page(question_data, styles):
    """Create content for one question page."""
    content = []
    
    # Question title
    content.append(Paragraph(f"Question {question_data['question_id']}", styles['QuestionTitle']))
    content.append(Spacer(1, 10))
    
    # Question text
    content.append(Paragraph("<b>Question:</b>", styles['SectionHeader']))
    question_text = question_data['question'].replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    content.append(Paragraph(question_text, styles['Answer']))
    content.append(Spacer(1, 15))
    
    # Low temperature answer
    content.append(Paragraph("<b>Low Temperature Answer:</b>", styles['SectionHeader']))
    low_temp = str(question_data['low_temp_answer']).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    content.append(Paragraph(low_temp, styles['Answer']))
    content.append(Spacer(1, 15))
    
    # High temperature answers
    content.append(Paragraph("<b>High Temperature Answers (10):</b>", styles['SectionHeader']))
    for idx, answer in enumerate(question_data['high_temp_answers'][:10]):
        answer_text = str(answer).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        content.append(Paragraph(f"{idx+1}. {answer_text}", styles['Answer']))
    content.append(Spacer(1, 15))
    
    # Pairwise DeBERTa Scores
    if question_data.get('pairwise_deberta_scores'):
        content.append(Paragraph("<b>Pairwise DeBERTa Classification Scores:</b>", styles['SectionHeader']))
        pairwise_data = [['Pair', 'Direction', 'Entail', 'Neutral', 'Contradict']]
        
        for score_info in question_data['pairwise_deberta_scores']:  # Show all pairs
            pair = score_info.get('pair', ('?', '?'))
            
            # i→j scores
            e_ij = score_info.get('entail_ij', 0.0)
            n_ij = score_info.get('neutral_ij', 0.0)
            c_ij = score_info.get('contradict_ij', 0.0)
            
            # j→i scores
            e_ji = score_info.get('entail_ji', 0.0)
            n_ji = score_info.get('neutral_ji', 0.0)
            c_ji = score_info.get('contradict_ji', 0.0)
            
            # Average scores
            e_avg = score_info.get('entail_avg', 0.0)
            n_avg = score_info.get('neutral_avg', 0.0)
            c_avg = score_info.get('contradict_avg', 0.0)
            
            # Add rows for i→j
            pairwise_data.append([
                f"({pair[0]},{pair[1]})",
                "→",
                f"{e_ij:.3f}",
                f"{n_ij:.3f}",
                f"{c_ij:.3f}"
            ])
            
            # Add rows for j→i
            pairwise_data.append([
                "",
                "←",
                f"{e_ji:.3f}",
                f"{n_ji:.3f}",
                f"{c_ji:.3f}"
            ])
            
            # Add row for average
            pairwise_data.append([
                "",
                "avg",
                f"{e_avg:.3f}",
                f"{n_avg:.3f}",
                f"{c_avg:.3f}"
            ])
        
        pairwise_table = Table(pairwise_data, colWidths=[0.8*inch, 0.6*inch, 0.8*inch, 0.8*inch, 0.8*inch])
        pairwise_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.lightblue, colors.lightcyan, colors.lightyellow])
        ]))
        
        content.append(pairwise_table)
        content.append(Spacer(1, 10))
        
        # Show total pairs count
        total_pairs = len(question_data['pairwise_deberta_scores'])
        content.append(Paragraph(
            f"<i>Total pairs: {total_pairs}</i>",
            styles['Normal']
        ))
        content.append(Spacer(1, 15))
    
    # Metrics table
    content.append(Paragraph("<b>Analysis Metrics:</b>", styles['SectionHeader']))
    
    metrics_data = [
        ['Metric', 'Value'],
        ['Embedding Semantic IDs', format_semantic_ids(question_data['embedding_semantic_ids'])],
        ['DeBERTa Semantic IDs', format_semantic_ids(question_data['deberta_semantic_ids'])],
        ['Embedding SE Score', format_score(question_data['embedding_se'])],
        ['DeBERTa SE Score', format_score(question_data['deberta_se'])],
        ['Embedding + Silhouette SE', format_score(question_data['embedding_silhouette_se'])],
        ['Average Silhouette Score', format_score(question_data['avg_silhouette_score'])]
    ]

    # KMedoids iteration diagnostics (if available in question_data)
    kmedoids_n_iter = question_data.get('kmedoids_n_iter', None)
    kmedoids_max_iter = question_data.get('kmedoids_max_iter', None)
    kmedoids_iter_per_k = question_data.get('kmedoids_iter_per_k', None)

    if kmedoids_n_iter is not None:
        metrics_data.append(['KMedoids iterations (final)', str(kmedoids_n_iter)])
    if kmedoids_max_iter is not None:
        metrics_data.append(['KMedoids max_iter', str(kmedoids_max_iter)])
    if kmedoids_iter_per_k:
        # Format per-k map into a short string, e.g. "k=2:5, k=3:12"
        try:
            iter_items = [f"k={k}:{v}" for k, v in sorted(kmedoids_iter_per_k.items())]
            iter_map_str = ", ".join(iter_items)
        except Exception:
            iter_map_str = str(kmedoids_iter_per_k)
        metrics_data.append(['KMedoids iterations per k', iter_map_str])
    
    metrics_table = Table(metrics_data, colWidths=[2.5*inch, 3*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    content.append(metrics_table)
    content.append(PageBreak())
    
    return content

def generate_pdf_report(questions_data, output_file='question_analysis_report.pdf'):
    """Generate the complete PDF report."""
    
    doc = SimpleDocTemplate(output_file, pagesize=A4, 
                          rightMargin=72, leftMargin=72,
                          topMargin=72, bottomMargin=18)
    
    styles = create_pdf_styles()
    content = []
    
    # Title page
    content.append(Paragraph("Question Analysis Report", styles['CustomTitle']))
    content.append(Spacer(1, 20))
    
    # Summary table
    content.append(Paragraph("<b>Summary:</b>", styles['SectionHeader']))
    summary_data = [
        ['Total Questions', str(len(questions_data))],
        ['Report Generated', f"{len(questions_data)} question pages"],
        ['Metrics Included', 'SE scores, Silhouette scores, Semantic IDs']
    ]
    
    summary_table = Table(summary_data, colWidths=[2*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT')
    ]))
    
    content.append(summary_table)
    content.append(PageBreak())
    
    # Generate pages for each question
    for question_data in questions_data:
        question_content = create_question_page(question_data, styles)
        content.extend(question_content)
    
    # Build PDF
    doc.build(content)
    print(f"✅ PDF report generated: {output_file}")

def find_latest_uncertainty_measures():
    """Find the latest uncertainty_measures.pkl file in the current directory and subdirectories."""
    import glob
    from pathlib import Path
    
    # Search patterns for uncertainty_measures.pkl files
    search_patterns = [
        'uncertainty_measures.pkl',
        '*/uncertainty_measures.pkl',
        '**/uncertainty_measures.pkl',
        'semantic_uncertainty/uncertainty_measures.pkl',
        'praveen/uncertainty/wandb/*/files/uncertainty_measures.pkl',
        'praveen/uncertainty/wandb/**/uncertainty_measures.pkl'
    ]
    
    all_files = []
    
    for pattern in search_patterns:
        files = glob.glob(pattern, recursive=True)
        all_files.extend(files)
    
    if not all_files:
        return None
    
    # Remove duplicates and get file info
    unique_files = list(set(all_files))
    
    # Sort by modification time (newest first)
    file_info = []
    for f in unique_files:
        try:
            stat = os.stat(f)
            file_info.append((f, stat.st_mtime))
        except OSError:
            continue
    
    if not file_info:
        return None
    
    # Sort by modification time (newest first)
    file_info.sort(key=lambda x: x[1], reverse=True)
    
    return [f[0] for f in file_info]  # Return list of files sorted by newest first

def main():
    """Main function to generate the PDF report."""
    import sys
    
    print("📄 Question Analysis PDF Generator")
    print("=" * 50)
    
    try:
        # Check for command line argument
        if len(sys.argv) > 1:
            uncertainty_file = sys.argv[1]
            print(f"🎯 Using specified file: {uncertainty_file}")
            if not os.path.exists(uncertainty_file):
                print(f"❌ Specified file not found: {uncertainty_file}")
                return
        else:
            # Use smart file discovery
            results_files = find_latest_uncertainty_measures()
            
            if not results_files:
                print("❌ No uncertainty_measures.pkl files found!")
                print("Searched in:")
                print("  - Current directory")
                print("  - semantic_uncertainty/ subdirectory") 
                print("  - praveen/uncertainty/wandb/ subdirectories")
                return
            
            # Show found files with timestamps
            print(f"📁 Found {len(results_files)} uncertainty_measures.pkl file(s):")
            for i, f in enumerate(results_files):
                try:
                    mtime = os.path.getmtime(f)
                    import datetime
                    timestamp = datetime.datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
                    size = os.path.getsize(f) / (1024*1024)  # Size in MB
                    print(f"  {i+1}. {f}")
                    print(f"     Modified: {timestamp}, Size: {size:.1f} MB")
                except OSError:
                    print(f"  {i+1}. {f} (cannot read file info)")
            
            # Use the latest one by default
            uncertainty_file = results_files[0]
            print(f"\\n🎯 Using LATEST file: {uncertainty_file}")
            
            # Option to choose a different file
            if len(results_files) > 1:
                try:
                    choice = input(f"\\nPress Enter to use latest, or enter number (1-{len(results_files)}) to choose different file: ").strip()
                    if choice:
                        idx = int(choice) - 1
                        if 0 <= idx < len(results_files):
                            uncertainty_file = results_files[idx]
                            print(f"✓ Selected: {uncertainty_file}")
                        else:
                            print("Invalid choice! Using latest file.")
                except (ValueError, KeyboardInterrupt):
                    print("\\nUsing latest file.")
        
        # Find generations file (optional)
        generations_file = None
        possible_generations = ['generated_answers.pkl', 'semantic_uncertainty/generated_answers.pkl']
        for f in possible_generations:
            if os.path.exists(f):
                generations_file = f
                break
        
        # generations_file is optional now
        if not generations_file:
            print("ℹ️ No generated_answers.pkl found, will use data from uncertainty file only")
        
        print(f"📊 Loading data from:")
        print(f"  - Uncertainty: {uncertainty_file}")
        print(f"  - Generations: {generations_file}")
        
        # Load the data
        uncertainty_data, generations_data = load_results_and_generations(uncertainty_file, generations_file)
        
        # Process the data
        print("🔄 Processing question data...")
        questions_data = create_question_report_data(uncertainty_data, generations_data)
        
        print(f"📝 Found {len(questions_data)} questions to process")
        
        # Generate PDF
        output_file = 'question_analysis_report.pdf'
        print(f"📄 Generating PDF report: {output_file}")
        generate_pdf_report(questions_data, output_file)
        
        print("🎉 PDF report generated successfully!")
        print(f"📁 Output file: {output_file}")
        
    except Exception as e:
        print(f"❌ Error generating PDF report: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()