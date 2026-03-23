def compute_metrics(y_true, y_pred):

    y_pred = (y_pred > 0.5).astype(np.float32)

    TP = np.sum(y_true * y_pred)
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)

    return dice, iou, precision, recall