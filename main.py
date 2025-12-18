import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from matplotlib import patches


class FaceLocalizer:
    def __init__(self, window_size=(24, 24), step_size=4, scale_factor=1.25):
        self.window_size = window_size
        self.step_size = step_size
        self.scale_factor = scale_factor

    def sliding_window(self, image, window_size, step_size):
        img_height, img_width = image.shape[:2]
        win_height, win_width = window_size

        for y in range(0, img_height - win_height + 1, step_size):
            for x in range(0, img_width - win_width + 1, step_size):
                window = image[y:y + win_height, x:x + win_width]
                yield x, y, window

    def image_pyramid(self, image, min_size=(24, 24)):
        yield 1.0, image

        current_image = image.copy()

        while True:
            new_width = int(current_image.shape[1] / self.scale_factor)
            new_height = int(current_image.shape[0] / self.scale_factor)

            if new_width < min_size[0] or new_height < min_size[1]:
                break

            current_image = np.array(
                Image.fromarray(current_image).resize((new_width, new_height), Image.Resampling.BILINEAR)
            )

            scale = current_image.shape[1] / image.shape[1]

            yield scale, current_image

    def localize_candidates(self, image):
        candidates = []

        if len(image.shape) == 3:
            image_gray = np.array(Image.fromarray(image).convert('L'))
        else:
            image_gray = image

        for scale, scaled_image in self.image_pyramid(image_gray, min_size=self.window_size):
            for (x, y, window) in self.sliding_window(
                    scaled_image,
                    self.window_size,
                    self.step_size
            ):
                if window.shape[0] != self.window_size[1] or \
                        window.shape[1] != self.window_size[0]:
                    continue

                orig_x = int(x / scale)
                orig_y = int(y / scale)
                orig_width = int(self.window_size[0] / scale)
                orig_height = int(self.window_size[1] / scale)

                candidates.append({
                    'x': orig_x,
                    'y': orig_y,
                    'width': orig_width,
                    'height': orig_height,
                    'scale': scale,
                    'window': window
                })

        return candidates

    def visualize_candidates(self, image, candidates, max_display=50):
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image, cmap='gray')

        display_candidates = candidates[:max_display]

        for candidate in display_candidates:
            x, y = candidate['x'], candidate['y']
            w, h = candidate['width'], candidate['height']

            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=1,
                edgecolor='red',
                facecolor='none',
                alpha=0.5
            )
            ax.add_patch(rect)

        ax.set_title(f'Кандидаты (показано {len(display_candidates)} из {len(candidates)})')
        ax.axis('off')
        plt.tight_layout()
        plt.show()


class HaarFeature:
    def __init__(self, feature_type, position, size):
        self.feature_type = feature_type
        self.x, self.y = position
        self.width, self.height = size

    def compute_feature(self, integral_image):
        x, y, w, h = self.x, self.y, self.width, self.height

        if self.feature_type == 1:  # две вертикальные полосы
            left = self.rect_sum(integral_image, x, y, w // 2, h)
            right = self.rect_sum(integral_image, x + w // 2, y, w // 2, h)
            return left - right

        elif self.feature_type == 2:  # две горизонтальные полосы
            top = self.rect_sum(integral_image, x, y, w, h // 2)
            bottom = self.rect_sum(integral_image, x, y + h // 2, w, h // 2)
            return top - bottom

        elif self.feature_type == 3:  # три вертикальные полосы
            w_third = w // 3
            left = self.rect_sum(integral_image, x, y, w_third, h)
            middle = self.rect_sum(integral_image, x + w_third, y, w_third, h)
            right = self.rect_sum(integral_image, x + 2 * w_third, y, w_third, h)
            return (left + right) - middle

        elif self.feature_type == 4:  # три горизонтальные полосы
            h_third = h // 3
            top = self.rect_sum(integral_image, x, y, w, h_third)
            middle = self.rect_sum(integral_image, x, y + h_third, w, h_third)
            bottom = self.rect_sum(integral_image, x, y + 2 * h_third, w, h_third)
            return (top + bottom) - middle

        elif self.feature_type == 5:  # квадрат 2x2 с диагональю
            w_half, h_half = w // 2, h // 2
            top_left = self.rect_sum(integral_image, x, y, w_half, h_half)
            top_right = self.rect_sum(integral_image, x + w_half, y, w_half, h_half)
            bottom_left = self.rect_sum(integral_image, x, y + h_half, w_half, h_half)
            bottom_right = self.rect_sum(integral_image, x + w_half, y + h_half, w_half, h_half)
            return (top_left + bottom_right) - (top_right + bottom_left)

    def rect_sum(self, integral_image, x, y, width, height):
        x, y = int(x), int(y)
        width, height = int(width), int(height)

        bottom_right = integral_image[y + height, x + width]
        top_right = integral_image[y, x + width]
        bottom_left = integral_image[y + height, x]
        top_left = integral_image[y, x]

        return bottom_right - top_right - bottom_left + top_left


def compute_integral_image(image):
    height, width = image.shape

    integral = np.zeros((height + 1, width + 1))

    integral[1:, 1:] = np.cumsum(np.cumsum(image, axis=0), axis=1)

    return integral


def generate_haar_features(window_size=(24, 24), min_feature_size=(4, 4)):
    features = []
    win_width, win_height = window_size
    min_w, min_h = min_feature_size

    for width in range(min_w, win_width + 1, 2):
        for height in range(min_h, win_height + 1, 2):
            for x in range(0, win_width - width + 1, 2):
                for y in range(0, win_height - height + 1, 2):
                    # две вертикальный полосы
                    if width >= 2 * min_w:
                        features.append(HaarFeature(1, (x, y), (width, height)))

                    # две горизонтальные полосы
                    if height >= 2 * min_h:
                        features.append(HaarFeature(2, (x, y), (width, height)))

                    # три вертикальные полосы
                    if width >= 3 * min_w:
                        features.append(HaarFeature(3, (x, y), (width, height)))

                    # три горизонтальные полосы
                    if height >= 3 * min_h:
                        features.append(HaarFeature(4, (x, y), (width, height)))

                    # квадрат 2x2
                    if width >= 2 * min_w and height >= 2 * min_h:
                        features.append(HaarFeature(5, (x, y), (width, height)))

    print(f"сгенерировано {len(features)} признаков Хаара")
    return features


def compute_features_for_dataset(images, features):
    n_samples = len(images)
    n_features = len(features)

    print(f"вычисление {n_features} признаков для {n_samples} изображений")

    feature_matrix = np.zeros((n_samples, n_features))

    for i, image in enumerate(images):
        integral = compute_integral_image(image)

        for j, feature in enumerate(features):
            feature_matrix[i, j] = feature.compute_feature(integral)

    print("вычисление признаков завершено!")
    return feature_matrix


def compute_features_batch(windows, features):
    """
    БЫСТРОЕ вычисление признаков для пакета окон
    Использует векторизацию где возможно
    """
    n_samples = len(windows)
    n_features = len(features)

    feature_matrix = np.zeros((n_samples, n_features), dtype=np.float32)

    # Предвычисляем интегральные изображения для всех окон
    integrals = [compute_integral_image(w) for w in windows]

    # Вычисляем все признаки
    for j, feature in enumerate(features):
        for i, integral in enumerate(integrals):
            feature_matrix[i, j] = feature.compute_feature(integral)

    return feature_matrix


def save_features(feature_matrix, labels, filename='features.npz'):
    np.savez_compressed(
        filename,
        features=feature_matrix,
        labels=labels
    )
    print(f"признаки сохранены в {filename}")
    print(f"размер файла: {os.path.getsize(filename) / 1024 / 1024:.2f} мб")


def load_features(filename='features.npz'):
    data = np.load(filename)
    print(f"признаки загружены из {filename}")
    return data['features'], data['labels']


def visualize_haar_feature(feature, image):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Оригинал')
    axes[0].axis('off')

    mask = np.zeros_like(image, dtype=float)
    x, y, w, h = feature.x, feature.y, feature.width, feature.height

    if feature.feature_type == 1:  # две вертикальные
        mask[y:y + h, x:x + w // 2] = 1.0
        mask[y:y + h, x + w // 2:x + w] = -1.0
    elif feature.feature_type == 2:  # две горизонтальные
        mask[y:y + h // 2, x:x + w] = 1.0
        mask[y + h // 2:y + h, x:x + w] = -1.0

    axes[1].imshow(mask, cmap='RdBu', vmin=-1, vmax=1)
    axes[1].set_title(f'признак (тип {feature.feature_type})')
    axes[1].axis('off')

    integral = compute_integral_image(image)
    value = feature.compute_feature(integral)

    axes[2].text(0.5, 0.5, f'Значение:\n{value:.2f}',
                 ha='center', va='center', fontsize=20)
    axes[2].set_title('Вычисленное значение')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()


class FaceDatasetLoader:
    def __init__(self, images_dir='images', annotations_file='faces. csv'):
        self.images_dir = images_dir
        self.annotations_file = annotations_file
        self.annotations = None

    def load_annotations(self):
        print("чтение данных из файла")
        self.annotations = pd.read_csv(self.annotations_file)
        print(f"прочитано {len(self.annotations)} строк")

        unique_images = self.annotations['image_name'].nunique()
        print(f"уникальных изображений:  {unique_images}")
        print(f"среднее количество лиц на изображение: {len(self.annotations) / unique_images:.1f}")

        return self.annotations

    def get_all_faces_in_image(self, image_name):
        faces = self.annotations[self.annotations['image_name'] == image_name]
        face_boxes = []

        for _, row in faces.iterrows():
            face_boxes.append((
                int(row['x0']),
                int(row['y0']),
                int(row['x1']),
                int(row['y1'])
            ))

        return face_boxes

    def get_unique_images(self):
        return self.annotations['image_name'].unique()

    def visualize_annotations(self, num_samples=5):
        unique_images = self.get_unique_images()
        sample_images = np.random.choice(unique_images, min(num_samples, len(unique_images)), replace=False)

        fig, axes = plt.subplots(1, len(sample_images), figsize=(15, 3))
        if len(sample_images) == 1:
            axes = [axes]

        for idx, image_name in enumerate(sample_images):
            img_path = os.path.join(self.images_dir, image_name)

            if not os.path.exists(img_path):
                continue

            img = Image.open(img_path)
            img_array = np.array(img)

            axes[idx].imshow(img_array)

            all_faces = self.get_all_faces_in_image(image_name)

            for face_box in all_faces:
                x0, y0, x1, y1 = face_box
                width = x1 - x0
                height = y1 - y0

                rect = patches.Rectangle(
                    (x0, y0), width, height,
                    linewidth=2, edgecolor='lime', facecolor='none'
                )
                axes[idx].add_patch(rect)

            axes[idx].set_title(f"{image_name}\n{len(all_faces)} лиц", fontsize=8)
            axes[idx].axis('off')

        plt.tight_layout()
        plt.show()

    def extract_positive_samples(self, image_names, target_size=(24, 24)):
        samples = []
        labels = []

        for image_name in image_names:
            img_path = os.path.join(self.images_dir, image_name)

            if not os.path.exists(img_path):
                continue

            img = Image.open(img_path).convert('L')
            img_array = np.array(img)

            all_faces = self.get_all_faces_in_image(image_name)

            for face_box in all_faces:
                x0, y0, x1, y1 = face_box

                if x0 < 0 or y0 < 0 or x1 > img_array.shape[1] or y1 > img_array.shape[0]:
                    print(f"некорректные координаты в {image_name}:   ({x0},{y0})-({x1},{y1})")
                    continue

                if x1 <= x0 or y1 <= y0:
                    print(f"нулевая область в {image_name}")
                    continue

                face = img_array[y0:y1, x0:x1]

                if face.size == 0:
                    print(f"пустая область в {image_name}")
                    continue

                face_resized = np.array(Image.fromarray(face).resize(target_size, Image.Resampling.BILINEAR))

                samples.append(face_resized)
                labels.append(1)

        return np.array(samples), np.array(labels)

    def extract_negative_samples(self, image_names, target_size=(24, 24), negatives_per_image=5):
        samples = []
        labels = []

        for image_name in image_names:
            img_path = os.path.join(self.images_dir, image_name)

            if not os.path.exists(img_path):
                continue

            img = Image.open(img_path).convert('L')
            img_array = np.array(img)
            img_h, img_w = img_array.shape

            all_faces = self.get_all_faces_in_image(image_name)

            if len(all_faces) == 0:
                continue

            avg_face_w = int(np.mean([f[2] - f[0] for f in all_faces]))
            avg_face_h = int(np.mean([f[3] - f[1] for f in all_faces]))

            if avg_face_w <= 0 or avg_face_h <= 0:
                continue

            attempts = 0
            generated = 0
            max_attempts = negatives_per_image * 20

            while generated < negatives_per_image and attempts < max_attempts:
                attempts += 1

                if img_w <= avg_face_w or img_h <= avg_face_h:
                    break

                random_x0 = np.random.randint(0, img_w - avg_face_w)
                random_y0 = np.random.randint(0, img_h - avg_face_h)
                random_x1 = random_x0 + avg_face_w
                random_y1 = random_y0 + avg_face_h

                is_valid = True
                for face_box in all_faces:
                    iou = self._calculate_iou(
                        (random_x0, random_y0, random_x1, random_y1),
                        face_box
                    )

                    if iou >= 0.3:
                        is_valid = False
                        break

                if is_valid:
                    negative_patch = img_array[random_y0:random_y1, random_x0:random_x1]

                    if negative_patch.size > 0:
                        negative_resized = np.array(
                            Image.fromarray(negative_patch).resize(target_size, Image.Resampling.BILINEAR)
                        )
                        samples.append(negative_resized)
                        labels.append(0)
                        generated += 1

        return np.array(samples), np.array(labels)

    def _calculate_iou(self, box1, box2):
        x0_1, y0_1, x1_1, y1_1 = box1
        x0_2, y0_2, x1_2, y1_2 = box2

        xi0 = max(x0_1, x0_2)
        yi0 = max(y0_1, y0_2)
        xi1 = min(x1_1, x1_2)
        yi1 = min(y1_1, y1_2)

        inter_width = max(0, xi1 - xi0)
        inter_height = max(0, yi1 - yi0)
        inter_area = inter_width * inter_height

        box1_area = (x1_1 - x0_1) * (y1_1 - y0_1)
        box2_area = (x1_2 - x0_2) * (y1_2 - y0_2)

        union_area = box1_area + box2_area - inter_area

        iou = inter_area / union_area if union_area > 0 else 0
        return iou

    def prepare_dataset(self, train_size=100, test_size=30, target_size=(24, 24),
                        negatives_per_image=5, random_state=42):
        np.random.seed(random_state)

        unique_images = self.get_unique_images()
        print(f"всего уникальных изображений: {len(unique_images)}")

        total_needed = train_size + test_size

        np.random.shuffle(unique_images)
        train_images = unique_images[:train_size]
        test_images = unique_images[train_size: train_size + test_size]

        print(f"train изображений: {len(train_images)}")
        print(f"test изображений:   {len(test_images)}")

        print("\nизвлечение позитивных примеров (train)")
        X_train_pos, y_train_pos = self.extract_positive_samples(train_images, target_size)
        print(f"позитивных:   {len(X_train_pos)}")

        print("генерация негативных примеров (train)")
        X_train_neg, y_train_neg = self.extract_negative_samples(
            train_images, target_size, negatives_per_image
        )
        print(f"негативных:  {len(X_train_neg)}")

        X_train = np.concatenate([X_train_pos, X_train_neg])
        y_train = np.concatenate([y_train_pos, y_train_neg])

        print("\nизвлечение позитивных примеров (test)")
        X_test_pos, y_test_pos = self.extract_positive_samples(test_images, target_size)
        print(f"позитивных:  {len(X_test_pos)}")

        print("генерация негативных примеров (test)")
        X_test_neg, y_test_neg = self.extract_negative_samples(
            test_images, target_size, negatives_per_image
        )
        print(f"негативных:   {len(X_test_neg)}")

        X_test = np.concatenate([X_test_pos, X_test_neg])
        y_test = np.concatenate([y_test_pos, y_test_neg])

        print(f"\n{'Train':20} {len(X_train):>10} {len(X_train_pos):>10} {len(X_train_neg):>10}")
        print(f"{'Test':20} {len(X_test):>10} {len(X_test_pos):>10} {len(X_test_neg):>10}")
        print("-" * 60)
        print(f"{'Размер примера':20} {target_size[0]}×{target_size[1]} пикселей")

        return X_train, y_train, X_test, y_test

    def visualize_samples(self, X, y, num_samples=10):
        fig, axes = plt.subplots(2, num_samples, figsize=(15, 4))

        pos_indices = np.where(y == 1)[0]
        if len(pos_indices) > 0:
            pos_samples = np.random.choice(pos_indices, min(num_samples, len(pos_indices)), replace=False)
            for i, idx in enumerate(pos_samples):
                if i < num_samples:
                    axes[0, i].imshow(X[idx], cmap='gray')
                    axes[0, i].set_title('лицо', fontsize=8, color='green')
                    axes[0, i].axis('off')

        neg_indices = np.where(y == 0)[0]
        if len(neg_indices) > 0:
            neg_samples = np.random.choice(neg_indices, min(num_samples, len(neg_indices)), replace=False)
            for i, idx in enumerate(neg_samples):
                if i < num_samples:
                    axes[1, i].imshow(X[idx], cmap='gray')
                    axes[1, i].set_title('не лицо', fontsize=8, color='red')
                    axes[1, i].axis('off')

        plt.tight_layout()
        plt.show()


from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import time


class ViolaJonesDetector:
    def __init__(self, n_estimators=10, window_size=(32, 32), min_feature_size=(4, 4)):
        self.n_estimators = n_estimators
        self.window_size = window_size
        self.min_feature_size = min_feature_size

        self.haar_features = None
        self.classifier = None

    def generate_features(self):
        print("1. признаки Хаара")

        self.haar_features = generate_haar_features(
            window_size=self.window_size,
            min_feature_size=self.min_feature_size
        )

        print(f"размер окна: {self.window_size}")
        print(f"минимальный размер признака:  {self.min_feature_size}")
        print(f"всего признаков: {len(self.haar_features):,}")

        return self.haar_features

    def compute_features(self, X, save_path=None):
        print("2. вычисляем признаки")

        start_time = time.time()

        feature_matrix = compute_features_for_dataset(X, self.haar_features)

        elapsed = time.time() - start_time
        print(f"время вычисления: {elapsed:.1f} сек")
        print(f"размер матрицы признаков: {feature_matrix.shape}")

        if save_path:
            print(f"\nсохранение в {save_path}")
            np.savez_compressed(save_path, features=feature_matrix)
            file_size = os.path.getsize(save_path) / 1024 / 1024

        return feature_matrix

    def train(self, X_train_features, y_train):
        print("3. обучаем AdaBoost")

        print(f"количество слабых классификаторов: {self.n_estimators}")
        print(f"размер обучающей выборки: {len(X_train_features)}")
        print(f"количество признаков:  {X_train_features.shape[1]: ,}")

        base_estimator = DecisionTreeClassifier(max_depth=1, random_state=42)

        self.classifier = AdaBoostClassifier(
            estimator=base_estimator,
            n_estimators=self.n_estimators,
            random_state=42,
        )

        print("\nобучение")
        start_time = time.time()

        self.classifier.fit(X_train_features, y_train)

        elapsed = time.time() - start_time
        print(f"время обучения: {elapsed:.1f} сек")
        print("обучение завершено!")

        return self.classifier

    def evaluate(self, X_features, y_true, dataset_name="Dataset"):
        print(f"оцениваем на {dataset_name.upper()}")

        y_pred = self.classifier.predict(X_features)
        accuracy = accuracy_score(y_true, y_pred)
        print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

        cm = confusion_matrix(y_true, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"                 Предсказание")
        print(f"               Не лицо  Лицо")
        print(f"Факт Не лицо   {cm[0, 0]: >6}  {cm[0, 1]: >6}")
        print(f"       Лицо      {cm[1, 0]:>6}  {cm[1, 1]:>6}")

        tn, fp, fn, tp = cm.ravel()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        print(f"метрики:")
        print(f"  True Positives (TP):   {tp:>6}")
        print(f"  True Negatives (TN):   {tn:>6}")
        print(f"  False Positives (FP):  {fp:>6}")
        print(f"  False Negatives (FN):  {fn:>6}")

        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:     {recall:.4f}")
        print(f"  F1-Score:   {f1:.4f}")

        return {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def get_feature_importances(self, top_k=10):
        print(f"топ-{top_k} самых важных признаков")

        importances = np.zeros(len(self.haar_features))

        for estimator, weight in zip(self.classifier.estimators_, self.classifier.estimator_weights_):
            importances += weight * estimator.feature_importances_

        importances = importances / importances.sum()

        top_indices = np.argsort(importances)[::-1][:top_k]

        print(f"\n{'Ранг':<6} {'Важность':<12} {'Тип':<6} {'Позиция':<15} {'Размер':<10}")
        print("-" * 70)

        for rank, idx in enumerate(top_indices, 1):
            feature = self.haar_features[idx]
            importance = importances[idx]

            feature_types = {
                1: "2-верт",
                2: "2-гориз",
                3: "3-верт",
                4: "3-гориз",
                5: "2x2-диаг"
            }

            print(f"{rank:<6} {importance:<12.6f} {feature_types[feature.feature_type]:<6} "
                  f"({feature.x: >2},{feature.y:>2}){' ' * 6} {feature.width}x{feature.height}")

        return importances, top_indices

    def save_model(self, filepath='viola_jones_model.pkl'):
        import pickle

        model_data = {
            'classifier': self.classifier,
            'haar_features': self.haar_features,
            'window_size': self.window_size,
            'n_estimators': self.n_estimators
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        file_size = os.path.getsize(filepath) / 1024 / 1024
        print(f"\nмодель сохранена в {filepath} ({file_size:.2f} MB)")

    def load_model(self, filepath='viola_jones_model.pkl'):
        import pickle

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.classifier = model_data['classifier']
        self.haar_features = model_data['haar_features']
        self.window_size = model_data['window_size']
        self.n_estimators = model_data['n_estimators']

        print(f"модель загружена из {filepath}")

    def detect_faces(self, image_path, scale_factor=1.2, step_size=8,
                     threshold=0.5, nms_threshold=0.3, min_face_size=None, batch_size=1000):
        img = Image.open(image_path).convert('L')
        img_array = np.array(img)

        print(f"изображение:   {image_path}")
        print(f"размер:   {img_array.shape[1]}×{img_array.shape[0]} пикселей")
        print(f"окно детектора:  {self.window_size}")

        if min_face_size is None:
            min_face_size = self.window_size

        print(f"минимальный размер лица:    {min_face_size}")
        print(f"шаг скольжения:  {step_size}")
        print(f"масштабирование:  {scale_factor}")
        print(f"размер пакета: {batch_size}")

        localizer = FaceLocalizer(
            window_size=self.window_size,
            step_size=step_size,
            scale_factor=scale_factor
        )

        print("\nпоиск кандидатов...")
        candidates = localizer.localize_candidates(img_array)
        print(f"найдено кандидатов (всего): {len(candidates)}")

        # фильтруем по минимальному размеру лица
        filtered_candidates = []
        for c in candidates:
            if (min_face_size[0] * 0.8 <= c['width'] <= min_face_size[0] * 3.0 and
            c['height'] >= min_face_size[1] * 0.8 and
            c['height'] <= min_face_size[1] * 3.0):
                filtered_candidates.append(c)

        candidates = filtered_candidates
        print(f"кандидаты после фильтрации:  {len(candidates)}")

        if len(candidates) == 0:
            print("нет подходящих кандидатов!")
            return []

        print("\nклассификация кандидатов в пакетах")
        detections = []
        n_batches = (len(candidates) + batch_size - 1) // batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(candidates))
            batch_candidates = candidates[start_idx:end_idx]

            print(f"  пакет {batch_idx + 1}/{n_batches} ({len(batch_candidates)} окон)", end=' ')

            windows = [c['window'] for c in batch_candidates]
            batch_features = compute_features_batch(windows, self.haar_features)

            predictions = self.classifier.predict(batch_features)

            if hasattr(self.classifier, 'predict_proba'):
                confidences = self.classifier.predict_proba(batch_features)[:, 1]
            else:
                confidences = self.classifier.decision_function(batch_features)
                confidences = 1 / (1 + np.exp(-confidences))

            for i, (pred, conf) in enumerate(zip(predictions, confidences)):
                if pred == 1 and conf >= threshold:
                    c = batch_candidates[i]
                    detections.append({
                        'x': c['x'],
                        'y': c['y'],
                        'width': c['width'],
                        'height': c['height'],
                        'confidence': conf
                    })

        print(f"классификация завершена")
        print(f"найдено детекций (до подавления немаксимумов): {len(detections)}")

        if len(detections) > 0:
            start = time.time()
            detections = self._non_maximum_suppression(detections, nms_threshold)
            print(f"найдено детекций (после подавления немаксимумов): {len(detections)} [{time.time() - start:.1f}с]")

        return detections

    def _non_maximum_suppression(self, detections, threshold=0.3):
        if len(detections) == 0:
            return []

        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

        keep = []

        while len(detections) > 0:
            best = detections[0]
            keep.append(best)
            detections = detections[1:]

            filtered = []
            for det in detections:
                iou = self._calculate_iou_detections(best, det)
                if iou < threshold:
                    filtered.append(det)

            detections = filtered

        return keep

    def _calculate_iou_detections(self, det1, det2):
        x1_min = det1['x']
        y1_min = det1['y']
        x1_max = det1['x'] + det1['width']
        y1_max = det1['y'] + det1['height']

        x2_min = det2['x']
        y2_min = det2['y']
        x2_max = det2['x'] + det2['width']
        y2_max = det2['y'] + det2['height']

        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)

        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)

        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0

    def visualize_detections(self, image_path, detections, save_path=None):
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img_array = np.array(img)

        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(img_array)

        for i, det in enumerate(detections):
            x, y = det['x'], det['y']
            w, h = det['width'], det['height']
            conf = det['confidence']

            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=3,
                edgecolor='lime',
                facecolor='none'
            )
            ax.add_patch(rect)

            ax.text(
                x, y - 10,
                f'лицо {i + 1}:  {conf:.2f}',
                bbox=dict(boxstyle='round', facecolor='lime', alpha=0.8),
                fontsize=10,
                color='black',
                weight='bold'
            )

        ax.set_title(f'Найдено лиц: {len(detections)}', fontsize=16, weight='bold')
        ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"результат сохранён в {save_path}")

        plt.show()

        print(f"\nДетали обнаруженных лиц:")
        print(f"{'№':<4} {'X':<8} {'Y': <8} {'Ширина':<10} {'Высота':<10} {'Уверенность':<12}")
        for i, det in enumerate(detections, 1):
            print(f"{i:<4} {det['x']:<8} {det['y']:<8} {det['width']:<10} "
                  f"{det['height']:<10} {det['confidence']:<12.4f}")


def measure_face_size(image_path):
    from matplotlib.widgets import RectangleSelector

    img = Image.open(image_path)
    img_array = np.array(img)

    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img_array)
    ax.set_title("Выдели прямоугольником одно лицо, закрой окно")

    coords = {'x0': 0, 'y0': 0, 'x1': 0, 'y1': 0}

    def onselect(eclick, erelease):
        coords['x0'] = int(eclick.xdata)
        coords['y0'] = int(eclick.ydata)
        coords['x1'] = int(erelease.xdata)
        coords['y1'] = int(erelease.ydata)

    selector = RectangleSelector(ax, onselect, useblit=True,
                                 button=[1], minspanx=5, minspany=5,
                                 spancoords='pixels', interactive=True)

    plt.show()

    width = coords['x1'] - coords['x0']
    height = coords['y1'] - coords['y0']

    print(f"\nРазмер лица:")
    print(f"   Ширина:   {width}px")
    print(f"   Высота:  {height}px")
    print(f"\nИспользуем min_face_size=({width - 10}, {height - 10})")

    return (width - 10, height - 10)


def test_detection():
    print("обрабатываем групповое фото")

    detector = ViolaJonesDetector()

    try:
        detector.load_model('viola_jones_model.pkl')
    except FileNotFoundError:
        return

    face_size = measure_face_size('group.jpg')

    detections = detector.detect_faces(
        image_path='group.jpg',
        scale_factor=1.1,
        step_size=8,
        threshold=0.71,
        nms_threshold=0.3,
        min_face_size=face_size
    )

    detector.visualize_detections(
        image_path='group.jpg',
        detections=detections,
        save_path='group_detected.jpg'
    )


if __name__ == '__main__':
    print("подготавливаем данные")

    loader = FaceDatasetLoader(
        images_dir='images',
        annotations_file='faces.csv'
    )

    annotations = loader.load_annotations()
    loader.visualize_annotations(num_samples=5)

    X_train, y_train, X_test, y_test = loader.prepare_dataset(
        train_size=100,
        test_size=30,
        target_size=(32, 32),
        negatives_per_image=2,
        random_state=42
    )

    unique, counts = np.unique(y_train, return_counts=True)
    for label, count in zip(unique, counts):
        label_name = "Лицо" if label == 1 else "Не лицо"
        print(f" Класс {label} ({label_name}): {count} ({count / len(y_train) * 100:.1f}%)")

    loader.visualize_samples(X_train, y_train, num_samples=10)

    print("обучение детектора Виолы-Джонса")

    detector = ViolaJonesDetector(
        n_estimators=20,
        window_size=(32, 32),
        min_feature_size=(4, 4)
    )

    detector.generate_features()
    X_train_features = detector.compute_features(X_train, save_path='train_features.npz')
    X_test_features = detector.compute_features(X_test, save_path='test_features.npz')
    detector.train(X_train_features, y_train)

    print("оценка качества")

    train_metrics = detector.evaluate(X_train_features, y_train, dataset_name="Train")
    test_metrics = detector.evaluate(X_test_features, y_test, dataset_name="Test")
    detector.get_feature_importances(top_k=20)
    detector.save_model('viola_jones_model.pkl')

    np.savez_compressed(
        'face_dataset.npz',
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test
    )

    print("все файлы готовы и сохранены")
    test_detection()
