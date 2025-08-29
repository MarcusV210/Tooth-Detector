import numpy as np # type: ignore

def to_detections(results):

    detections = []

    for r in results:
        boxes = r.boxes.xyxy  
        confs = r.boxes.conf  
        classes = r.boxes.cls 

        for box, conf, cls in zip(boxes, confs, classes):
            x1, y1, x2, y2 = box
            det = {
                "x": (x1 + x2) / 2,
                "y": (y1 + y2) / 2,
                "w": x2 - x1,
                "h": y2 - y1,
                "conf": float(conf),
                "class": int(cls)
            }
            detections.append(det)

    return detections

# 1. Separate upper vs lower arch (Y-axis clustering).
def separate_arches(detections):
    
    y_centers = [det['y'] for det in detections]
    mean_y = np.mean(y_centers)

    upper_teeth = [det for det in detections if det['y'] < mean_y]
    lower_teeth = [det for det in detections if det['y'] >= mean_y]

    return upper_teeth, lower_teeth

# 2. Divide left vs right quadrants (X-midline).
def divide_quadrants(teeth):

    x_centers = [det['x'] for det in teeth]
    mid_x = np.mean(x_centers)

    left_teeth = [det for det in teeth if det['x'] < mid_x]
    right_teeth = [det for det in teeth if det['x'] >= mid_x]

    return left_teeth, right_teeth


# 3. Sort teeth horizontally within quadrants and assign FDI sequentially.
def sort_teeth(teeth, quadrant):
    if quadrant not in [1,2,3,4]:
        raise ValueError(f"Quadrant needs be in [1,2,3,4]. Value of {quadrant} is not valid.")

    if quadrant in [1, 4]: #Right side
        return sorted(teeth, key=lambda t: t['x'])
    else:  #Left side
        return sorted(teeth, key=lambda t: t['x'], reverse=True)

def assign_fdi_numbers(upper_teeth, lower_teeth):

    labelled_teeth = {}
    q1_left, q1_right = divide_quadrants(upper_teeth)
    q3_left, q3_right = divide_quadrants(lower_teeth)

    # Q1
    q1 = sort_teeth(q1_right, quadrant=1)
    for i, tooth in enumerate(q1, start=1):
        labelled_teeth[10 + i] = tooth

    # Q2
    q2 = sort_teeth(q1_left, quadrant=2)
    for i, tooth in enumerate(q2, start=1):
        labelled_teeth[20 + i] = tooth

    # Q3
    q3 = sort_teeth(q3_left, quadrant=3)
    for i, tooth in enumerate(q3, start=1):
        labelled_teeth[30 + i] = tooth

    # Q4
    q4 = sort_teeth(q3_right, quadrant=4)
    for i, tooth in enumerate(q4, start=1):
        labelled_teeth[40 + i] = tooth

    return labelled_teeth

# 4. Handle missing teeth by skipping numbers where spacing is wide.
def detect_missing_teeth(labelled_teeth, threshold=1.5):

    missing = []

    for q in [1,2,3,4]:
        # Teeth in this quadrant
        q_teeth = sorted([k for k in labelled_teeth if str(k).startswith(str(q))])

        if len(q_teeth) < 2:
            continue  

        xs = [labelled_teeth[k]['x'] for k in q_teeth]
        gaps = np.diff(xs) # Gaps
        avg_gap = np.mean(np.abs(gaps))

        # Teeth with gaps
        for i, gap in enumerate(gaps):
            if abs(gap) > threshold * avg_gap:
                missing.append((q, q_teeth[i] + 1))

    return missing
