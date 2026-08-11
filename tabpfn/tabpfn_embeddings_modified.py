import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from tabpfn_extensions.embedding import TabPFNEmbedding



class TabPFNEmbeddingV2(TabPFNEmbedding):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_embeddings(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups: np.ndarray,
        X: np.ndarray,
        data_source: str,
    ) -> np.ndarray:
        """Extracts embeddings for the given dataset using the trained model.

        Args:
            X_train (np.ndarray): Training feature data.
            y_train (np.ndarray): Training target labels.
            groups (np.ndarray): Group label corresponding to training data.
            X (np.ndarray): Data for which embeddings are to be extracted.
            data_source (str): Specifies the data source ("test" for test data).

        Returns:
            np.ndarray: The extracted embeddings.

        Raises:
            ValueError: If no model is set before calling get_embeddings.

        """
        if self.model is None:
            raise ValueError("No model has been set.")

        # If no cross-validation is used, train and return embeddings directly

        if self.n_fold == 0:
            self.model.fit(X_train, y_train)
            return self.model.get_embeddings(X, data_source=data_source)
        elif self.n_fold >= 2:
            if data_source == "test":
                self.model.fit(X_train, y_train)
                return self.model.get_embeddings(X, data_source=data_source)
            else:
                from sklearn.model_selection import KFold

                # kf = KFold(n_splits=self.n_fold, shuffle=False)
                kf = StratifiedGroupKFold(n_splits=self.n_fold, shuffle=False) 
                embeddings = []
                for train_index, val_index in kf.split(X_train, y_train, groups):
                    # print(f"Fold: {len(embeddings) + 1}/{self.n_fold}") # Debugging line to track fold progress
                    X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
                    y_train_fold, _y_val_fold = y_train[train_index], y_train[val_index]
                    id_train_fold, id_val_fold = groups[train_index], groups[val_index]
                    self.model.fit(X_train_fold, y_train_fold)
                    embeddings.append(
                        self.model.get_embeddings(X_val_fold, data_source="test"),
                    )
                return np.concatenate(embeddings, axis=1)
        else:
            raise ValueError("n_fold must be greater than 1.")
        


