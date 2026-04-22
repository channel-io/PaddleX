# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

__all__ = ["cal_ocr_word_box"]

import numpy as np

# from .convert_points_and_boxes import convert_points_to_boxes

def is_vertical_text(box: np.ndarray):
    """Determine if the text box is vertical based on its aspect ratio."""

    width = box[:,0].max() - box[:,0].min()
    height = box[:,1].max() - box[:,1].min()
    if (height / width) > 1.5:
        return True
    else:
        return False

def cal_ocr_word_box(rec_str, box, rec_word_info):
    """Calculate the detection frame for each word based on the results of recognition and detection of ocr"""
    is_vertical = is_vertical_text(box)
    col_num, word_list, word_col_list, state_list = rec_word_info
    box = box.tolist()
    bbox_x_start = box[0][0]
    bbox_x_end = box[1][0]
    bbox_y_start = box[0][1]
    bbox_y_end = box[2][1]

    if is_vertical:
        cell_size = (bbox_y_end - bbox_y_start) / col_num
        bbox_size = bbox_y_end - bbox_y_start
        bbox_start = bbox_y_start
        def create_box(start, end):
            return (
                    (bbox_x_start, start), (bbox_x_start, end),
                    (bbox_x_end, end), (bbox_x_end, start)
                )
    else:
        cell_size = (bbox_x_end - bbox_x_start) / col_num
        bbox_size = bbox_x_end - bbox_x_start
        bbox_start = bbox_x_start
        def create_box(start, end):
            return (
                    (start, bbox_y_start), (end, bbox_y_start),
                    (end, bbox_y_end), (start, bbox_y_end)
                )

    # Flatten all chars with their CTC column positions and produce one
    # per-character box for every state (cn / en&num / symbol / splitter).
    chars = []
    cols = []
    size_samples = []
    for word, word_col in zip(word_list, word_col_list):
        chars.extend(word)
        cols.extend(word_col)
        if len(word_col) > 1:
            span = (word_col[-1] - word_col[0] + 1) * cell_size
            size_samples.append(span / (len(word_col) - 1))

    if not chars:
        return [], []

    avg_char_size = (
        float(np.mean(size_samples)) if size_samples
        else bbox_size / max(len(rec_str), 1)
    )

    word_box_list = []
    word_box_content_list = []
    for ch, col in zip(chars, cols):
        center = (col + 0.5) * cell_size
        cell_start = max(int(center - avg_char_size / 2), 0) + bbox_start
        cell_end = min(int(center + avg_char_size / 2), bbox_size) + bbox_start
        word_box_list.append(create_box(cell_start, cell_end))
        word_box_content_list.append(ch)

    return word_box_content_list, word_box_list


def sort_boxes(boxes, y_thresh=10):

    box_centers = [np.mean(box, axis=0) for box in boxes]
    items = list(zip(boxes, box_centers))
    items.sort(key=lambda x: x[1][1])

    lines = []
    current_line = []
    last_y = None
    for box, center in items:
        if last_y is None or abs(center[1] - last_y) < y_thresh:
            current_line.append((box, center))
        else:
            lines.append(current_line)
            current_line = [(box, center)]
        last_y = center[1]
    if current_line:
        lines.append(current_line)

    final_box = []
    for line in lines:
        line = sorted(line, key=lambda x: x[1][0])
        final_box.extend(box for box, center in line)

    return final_box
