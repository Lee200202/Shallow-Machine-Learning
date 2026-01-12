import pandas as pd
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import time
import warnings
from sklearn.model_selection import cross_val_score

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
# from sklearn.exceptions import ConvergenceWarning
# warnings.filterwarnings('ignore', category=ConvergenceWarning)


def load_att_faces(file_path='data/face_data.csv'):
    """
    載入 AT&T 人臉資料集 (Olivetti)。

    Args:
        file_path (str): CSV 檔案的路徑。

    Returns:
        tuple: (X, y, n, m)
            X (np.ndarray): 特徵矩陣 (樣本數 x 特徵數)。
            y (np.ndarray): 標籤向量 (樣本數,)。
            n (int): 影像高度。
            m (int): 影像寬度。
    """
    print(f"正在從 {file_path} 載入 AT&T 資料...")
    try:
        df = pd.read_csv(file_path)
        X = np.array(df.drop('target', axis=1)) # 特徵
        y = np.array(df['target'])              # 標籤
        # AT&T 影像是 64x64
        n, m = 64, 64
        print(f"AT&T 資料載入完成。 Shape X: {X.shape}, Shape y: {y.shape}")
        return X, y, n, m
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {file_path}")
        return None, None, None, None
    except Exception as e:
        print(f"載入 AT&T 資料時發生錯誤：{e}")
        return None, None, None, None

def load_yale_faces(file_path='data/allFaces.mat'):
    """
    載入 Yale Faces B 資料集。

    Args:
        file_path (str): .mat 檔案的路徑。

    Returns:
        tuple: (X, y, n, m)
            X (np.ndarray): 特徵矩陣 (特徵數 x 樣本數)，需要轉置。
            y (np.ndarray): 標籤向量 (樣本數,)。
            n (int): 影像高度。
            m (int): 影像寬度。
    """
    print(f"正在從 {file_path} 載入 Yale Faces 資料...")
    try:
        D = scipy.io.loadmat(file_path)
        X = D['faces'].T  # 轉置使得每一列是一個樣本 (樣本數 x 特徵數)
        # 建立標籤 y
        nfaces = np.ndarray.flatten(D['nfaces']) # 每個人的影像數量
        person_ids = np.ndarray.flatten(D['person']) # 人的 ID (通常是 1 到 38)

        y = []
        current_person_index = 0 # Scipy loadmat 後索引從 0 開始
        for i, count in enumerate(nfaces):
            person_label = i # 使用從 0 開始的索引作為標籤
            y.extend([person_label] * count)
        y = np.array(y)

        m = D['m'].item() # 影像寬度
        n = D['n'].item() # 影像高度

        # 驗證 X 和 y 的樣本數是否一致
        if X.shape[0] != len(y):
             print(f"警告：X 的樣本數 ({X.shape[0]}) 與 y 的標籤數 ({len(y)}) 不符。")
             # 嘗試修正 - 有些版本 .mat 讀取後 shape 可能不同
             if X.shape[1] == len(y):
                 print("偵測到 X 維度可能錯誤，嘗試轉置 X...")
                 X = X.T
             else:
                  raise ValueError("無法自動修正 X 與 y 的維度不匹配問題。")


        print(f"Yale Faces 資料載入完成。 Shape X: {X.shape}, Shape y: {y.shape}")
        return X, y, n, m
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {file_path}")
        return None, None, None, None
    except Exception as e:
        print(f"載入 Yale Faces 資料時發生錯誤：{e}")
        return None, None, None, None


def apply_pca(X_train, X_test, n_components):
    """
    應用主成分分析 (PCA)。
    """
    print(f"正在應用 PCA，目標 n_components={n_components}...")
    pca = PCA(n_components=n_components, svd_solver='auto', random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    print(f"PCA 完成。原始維度: {X_train.shape[1]}, PCA 後維度: {X_train_pca.shape[1]}")
    # Handle case where n_components was an int and resulted in fewer components
    actual_components = pca.n_components_
    if isinstance(n_components, float):
         print(f"PCA 保留了 {actual_components} 個主成分，以解釋至少 {n_components*100:.1f}% 的變異數。")
    print(f"保留的總變異數比例: {np.sum(pca.explained_variance_ratio_):.4f}")
    return X_train_pca, X_test_pca, pca


def train_and_evaluate(classifier, X_train, y_train, X_test, y_test, cv):
    """
    訓練分類器，評估效能並計時。
    """
    clf_name = classifier.__class__.__name__
    print(f"--- 開始訓練與評估: {clf_name} ---")

    # --- 執行5折交叉驗證 ---
    # 注意：cross_val_score 會對數據進行擬合，但我們這裡主要用它來獲取訓練階段的穩健評估
    # 實際的 classifier.fit() 仍然會在稍後對整個 X_train 進行，以用於 X_test 的預測
    print(f"開始{cv}折交叉驗證...")
    cv_scores = cross_val_score(classifier, X_train, y_train, cv=cv, scoring='accuracy')
    # 將交叉驗證的平均準確率作為訓練集準確率
    train_acc = cv_scores.mean()
    print(f"{cv}折交叉驗證平均準確率 : {train_acc:.4f}")

    start_fit = time.time()
    classifier.fit(X_train, y_train)
    end_fit = time.time()
    fit_time = end_fit - start_fit

    # train_acc = classifier.score(X_train, y_train)
    # print(f"訓練集準確率 : {train_acc:.4f}") 

    start_pred = time.time()
    y_pred = classifier.predict(X_test)
    end_pred = time.time()
    pred_time = end_pred - start_pred
    test_acc = accuracy_score(y_test, y_pred)

    print(f"測試集準確率: {test_acc:.4f}")

    total_time = fit_time + pred_time
    avg_time = total_time
    print(f"平均執行時間: {avg_time:.4f} 秒")
    print(f"--- {clf_name} 評估結束 ---")

    results = {
        'classifier': clf_name,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'total_time': avg_time
    }
    return results