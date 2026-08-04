import numpy as np
import torch
import copy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from omegaconf import OmegaConf

from utils.pytorch_models import TitanicMLPNet, TitanicEmbeddingMLPNet

def set_random_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def resolve_device(device_name):
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        print(f"Using device: {device}.")
        return device
    
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but torch.cuda.is_available() is False.")
    if device_name == "mps" and not torch.backends.mps.is_available():
           raise ValueError("MPS was requested, but torch.backends.mps.is_available() is False.")

    device = torch.device(device_name)
    print(f"Using device: {device}.")
    return device

def build_loss(loss_cfg):
    params = dict(loss_cfg.params)

    if loss_cfg.name == "cross_entropy":
        return nn.CrossEntropyLoss(**params)
    
    raise ValueError(f"Unknown loss: {loss_cfg.name}")

def build_optimizer(model, optimizer_cfg):
    params = dict(optimizer_cfg.params)

    if optimizer_cfg.name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            **params,
        )
    
    if optimizer_cfg.name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            **params,
        )
    
    if optimizer_cfg.name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            **params,
        )
    
    raise ValueError(f"Unknown optimizer: {optimizer_cfg.name}")

def build_scheduler(optimizer, scheduler_cfg):
    if scheduler_cfg is None:
        return None
    
    if not scheduler_cfg.get("enabled", False):
        return None
    
    params = dict(scheduler_cfg.params)

    if scheduler_cfg.name == "cosine_annealing":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            **params,
        )

    raise ValueError(
        f"Unknown scheduler: {scheduler_cfg.name}"
    )

def build_feature_tensors(
    X,
    numerical_columns,
    categorical_columns,
):
    numerical_columns = list(numerical_columns)

    categorical_columns = list(categorical_columns)

    numerical_values = X[numerical_columns].to_numpy(dtype=np.float32)
    numerical_tensor = torch.tensor(numerical_values, dtype=torch.float32)
    
    if categorical_columns:
        categorical_values = X[categorical_columns].to_numpy(dtype=np.int64)
        categorical_tensor = torch.tensor(categorical_values, dtype=torch.long)
    
    else:
        # Обычная OHE не имеет отдельного категориального тензора.
        categorical_tensor = torch.empty((len(X), 0), dtype=torch.long)
    
    return numerical_tensor, categorical_tensor

def evaluate_pytorch_model(model, dataloader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_examples = 0

    with torch.no_grad():
        for numerical_batch, categorical_batch, y_batch in dataloader:
            numerical_batch = numerical_batch.to(device)
            categorical_batch = categorical_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(
                numerical_batch,
                categorical_batch
            )
            loss = loss_fn(logits, y_batch)

            predictions = torch.argmax(logits, dim=1)

            batch_size = y_batch.size(0)
            # loss.item() - это средний loss на текущем batch.
            total_loss += loss.item() * batch_size
            correct_predictions += (predictions == y_batch).sum().item()
            total_examples += batch_size
    
    mean_loss = total_loss / total_examples
    accuracy = correct_predictions / total_examples

    return mean_loss, accuracy


def train_pytorch_model(
    X_train,
    y_train,
    model_cfg,
    dl_cfg,
    seed,
    feature_metadata,
    X_valid=None,
    y_valid=None,
    num_epochs=None,
):
    """
    Создаёт и обучает PyTorch-модель для классификации пассажиров.

    Функция поддерживает две архитектуры:

    - ``mlp`` — обычная MLP, получающая числовые и one-hot признаки;
    - ``embedding_mlp`` — MLP с отдельными ``nn.Embedding``-слоями
      для категориальных признаков.

    Если переданы ``X_valid`` и ``y_valid``, после обучения в модель
    загружается состояние лучшей validation-эпохи. При обучении без
    validation возвращается состояние модели после последней эпохи.
    """
    set_random_seed(seed) 
    device = resolve_device(dl_cfg.training.device)

    # Создание тензоров
    numerical_columns = list(feature_metadata["numerical_columns"])
    categorical_columns = list(feature_metadata["categorical_columns"])
    categorical_cardinalities = dict(
        feature_metadata["categorical_cardinalities"]
    ) 

    (
        numerical_tensor,
        categorical_tensor
    ) = build_feature_tensors(
        X=X_train,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns
    )

    target_tensor = torch.tensor(
        np.asarray(y_train, dtype=np.int64), dtype=torch.long
    )

    numerical_dim = len(numerical_columns)
    input_dim = numerical_dim
    output_dim = model_cfg.params.output_dim

    architecture = model_cfg.params.architecture

    if model_cfg.params.architecture == "mlp":
        if categorical_columns:
            raise ValueError(
                "architecture='mlp' cannot receive "
                "separate categorical features. "
                "Use one-hot encoding or "
                "architecture='embedding_mlp'."
            )

        model = TitanicMLPNet(
        input_dim=numerical_dim,
        hidden_dim=model_cfg.params.hidden_dim,
        output_dim=output_dim,
        activation_name=model_cfg.params.activation,
        dropout=model_cfg.params.get("dropout", 0.0),
        )    

    elif architecture == "embedding_mlp":
        if not categorical_columns:
            raise ValueError(
                "architecture='embedding_mlp' "
                "requires categorical features."
            )
        
        model = TitanicEmbeddingMLPNet(
            numerical_dim=numerical_dim,
            categorical_columns=categorical_columns,
            categorical_cardinalities=categorical_cardinalities,
            embedding_dims=dict(model_cfg.params.embedding_dims),
            hidden_dim=model_cfg.params.hidden_dim,
            output_dim=output_dim,
            activation_name=(model_cfg.params.activation),
            dropout=model_cfg.params.get("dropout", 0.0)
        )
    
    else:
        raise ValueError(
            f"Unknown PyTorch architecture: {model_cfg.params.architecture}"
        )
    
    model = model.to(device)

    # TensorDataset связывает X и y попарно:
    dataset = TensorDataset(
        numerical_tensor,
        categorical_tensor,
        target_tensor
    )

    dataloader = DataLoader(
        dataset,
        batch_size=dl_cfg.dataloader_params.batch_size,
        shuffle=dl_cfg.dataloader_params.shuffle,
        drop_last=dl_cfg.dataloader_params.drop_last,
        num_workers=dl_cfg.dataloader_params.num_workers,
        pin_memory=dl_cfg.dataloader_params.pin_memory,
        persistent_workers=(
            dl_cfg.dataloader_params.persistent_workers
            and dl_cfg.dataloader_params.num_workers > 0
        )
    )

    valid_dataloader = None

    if X_valid is not None and y_valid is not None:
        (
            valid_numerical_tensor,
            valid_categorical_tensor
        ) = build_feature_tensors(
            X=X_valid,
            numerical_columns=numerical_columns,
            categorical_columns=categorical_columns
        )

        valid_target_tensor = torch.tensor(
            np.asarray(y_valid, dtype=np.int64), dtype=torch.long
            )
        
        valid_dataset = TensorDataset(
            valid_numerical_tensor,
            valid_categorical_tensor,
            valid_target_tensor
        )

        valid_dataloader = DataLoader(
            valid_dataset,
            batch_size=dl_cfg.dataloader_params.batch_size,
            # Для validation всегда shuffle=False,
            # потому что мы не обучаемся, а просто оцениваем.
            shuffle=False,
            drop_last=False,
            num_workers=dl_cfg.dataloader_params.num_workers,
            pin_memory=dl_cfg.dataloader_params.pin_memory,
            persistent_workers=(
                dl_cfg.dataloader_params.persistent_workers
                and dl_cfg.dataloader_params.num_workers > 0
            ),
        )
    
    loss_fn = build_loss(dl_cfg.loss)

    if dl_cfg.training.eval_every_n_epochs <= 0:
        raise ValueError("eval_every_n_epochs must be greater than 0.")

    if num_epochs is None:
        num_epochs = dl_cfg.training.num_epochs

    optimizer = build_optimizer(
        model=model,
        optimizer_cfg=dl_cfg.optimizer,
    )

    scheduler_cfg = dl_cfg.get("scheduler")

    scheduler = build_scheduler(
        optimizer=optimizer,
        scheduler_cfg=scheduler_cfg,
    )   

    history = []
    best_checkpoint = None
    best_epoch = None
    best_valid_accuracy = -float("inf")
    best_valid_loss = float("inf")

    # Цикл обучения.
    for epoch in range(num_epochs):
        # evaluate_pytorch_model меняет режим в конце эпохи 
        # на eval во время подсчёта метрик, если выполняется условие,
        # поэтому модель надо возвращать обратно в train режим.
        model.train()

        current_learning_rate = optimizer.param_groups[0]["lr"]

        epoch_loss = 0.0
        correct_predictions = 0.0
        total_examples = 0

        for numerical_batch, categorical_batch, y_batch in dataloader:
            # Переносим датасет батчами внутри цикла для
            # оптимизированной работы с памятью - "batch-wise transfer".
            numerical_batch = numerical_batch.to(device)
            categorical_batch = categorical_batch.to(device)
            y_batch = y_batch.to(device)

            # В PyTorch градиенты по умолчанию накапливаются.
            # Поэтому перед новым batch нужно очистить старые градиенты.
            optimizer.zero_grad()

            # logits — это сырые score, не вероятности.
            logits = model(numerical_batch, categorical_batch)
            # Для CrossEntropyLoss не нужно заранее делать softmax.
            # Она сама внутри умеет работать с logits.
            loss = loss_fn(logits, y_batch)

            # Для вывода на график correct_predictions
            predictions = torch.argmax(logits, dim=1) 

            loss.backward()
            optimizer.step()

            batch_size = y_batch.size(0)
            epoch_loss += loss.item() * batch_size
            correct_predictions += (predictions == y_batch).sum().item()
            total_examples += batch_size

        train_loss = epoch_loss / total_examples
        train_accuracy = correct_predictions / total_examples

        row = {
            "epoch": epoch + 1,
            "learning_rate": current_learning_rate,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
        }

        # Шаг на каждой эпохе.
        if scheduler is not None:
            scheduler.step()

        should_evaluate = (
            valid_dataloader is not None
            and (epoch + 1) % dl_cfg.training.eval_every_n_epochs == 0 
        )

        if should_evaluate:
            valid_loss, valid_accuracy = evaluate_pytorch_model(
                model=model,
                dataloader=valid_dataloader,
                loss_fn=loss_fn,
                device=device,
            )

            row["valid_loss"] = valid_loss
            row["valid_accuracy"] = valid_accuracy

            is_best_epoch = (
                valid_accuracy > best_valid_accuracy
                or (
                    valid_accuracy == best_valid_accuracy
                    and valid_loss < best_valid_loss
                )
            )

            if is_best_epoch:
                best_epoch = epoch + 1
                best_valid_accuracy = valid_accuracy
                best_valid_loss = valid_loss
                # Создаём полноценный checkpoint,с которого в случае чего
                # можно будет продолжить обучение.
                best_checkpoint = {
                    "checkpoint_type": "best",
                    "epoch": best_epoch,

                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "optimizer_state_dict": copy.deepcopy(
                        optimizer.state_dict()
                        ),
                    
                    "scheduler_state_dict": (
                        copy.deepcopy(scheduler.state_dict())
                        if scheduler is not None
                        else None
                    ),

                    "model_name": model_cfg.name,
                    "model_type": "pytorch",
                    "architecture": model_cfg.params.architecture,
                    # OmegaConf.to_container(..., resolve=True) рекурсивно превращает и внешний конфиг,
                    # и вложенный embedding_dims в обычные Python-объекты.
                    "model_params": OmegaConf.to_container(
                        model_cfg.params, resolve=True
                    ),
                    "optimizer_name": dl_cfg.optimizer.name,
                    "optimizer_params": dict(dl_cfg.optimizer.params),

                    "scheduler_name": (
                        scheduler_cfg.name
                        if scheduler is not None
                        else None
                    ),

                    "scheduler_params": (
                        dict(scheduler_cfg.params)
                        if scheduler is not None
                        else {}
                    ),

                    "loss_name": dl_cfg.loss.name,
                    "loss_params": dict(dl_cfg.loss.params),

                    "seed": seed,
                    "input_dim": input_dim,
                    "output_dim": output_dim,

                    "feature_metadata": copy.deepcopy(feature_metadata),

                    "valid_accuracy": best_valid_accuracy,
                    "valid_loss": best_valid_loss,
                }
                
        
        history.append(row)

        if dl_cfg.training.verbose:
            message = (
                f"Epoch {epoch + 1}: "
                f"train_loss={train_loss:.4f}, "
                f"train_accuracy={train_accuracy:.4f}"
            )

            if "valid_loss" in row:
                message += (
                    f", valid_loss={row['valid_loss']:.4f}, "
                    f"valid_accuracy={row['valid_accuracy']:.4f}"
                )
            
            print(message)
        
    best_training_info = {
        "best_epoch": best_epoch,
        "best_valid_accuracy": best_valid_accuracy,
        "best_valid_loss": best_valid_loss,
    }

# 1. На CV выбрать лучшую epoch/архитектуру.
# 2. По CV определить разумное num_epochs.
# 3. Обучить final model на всём train, использовав это количество эпох.
# 4. Сохранить final_checkpoint через torch.save.
# 5. Использовать final_checkpoint для inference.
# final_checkpoint - “финальная модель после выбранного числа эпох на всех данных”.

    # final checkpoint на случай full train без validation
    final_checkpoint = {
        "checkpoint_type": "final",
        "epoch": num_epochs,

        "model_state_dict": copy.deepcopy(model.state_dict()),
        "optimizer_state_dict": copy.deepcopy(
            optimizer.state_dict()
            ),
                
        "scheduler_state_dict": (
            copy.deepcopy(scheduler.state_dict())
            if scheduler is not None
            else None
        ),

        "model_name": model_cfg.name,
        "model_type": "pytorch",
        "architecture": model_cfg.params.architecture,
        "model_params": OmegaConf.to_container(
            model_cfg.params, resolve=True
        ),

        "optimizer_name": dl_cfg.optimizer.name,
        "optimizer_params": dict(dl_cfg.optimizer.params),

        "scheduler_name": (
            scheduler_cfg.name
            if scheduler is not None
            else None
        ),

        "scheduler_params": (
            dict(scheduler_cfg.params)
            if scheduler is not None
            else {}
        ),

        "loss_name": dl_cfg.loss.name,
        "loss_params": dict(dl_cfg.loss.params),

        "seed": seed,

        "input_dim": input_dim,
        "output_dim": output_dim,

        "feature_metadata": copy.deepcopy(feature_metadata)        
    }

    # Откатываем модель с лучшим state в режиме CV или
    # обучаем модель на full train найденное кол-во эпох на CV. 
    if best_checkpoint is not None:
        model.load_state_dict(best_checkpoint["model_state_dict"])
        # Сохраняем для возможности возобновления обучения с этой точки.
        optimizer.load_state_dict(best_checkpoint["optimizer_state_dict"])

        if (
            scheduler is not None
            and best_checkpoint["scheduler_state_dict"] is not None
        ):
            scheduler.load_state_dict(
                best_checkpoint["scheduler_state_dict"]
            )

        checkpoint = best_checkpoint
    else:
        checkpoint = final_checkpoint

    return model, history, best_training_info, checkpoint          

def predict_pytorch_model(model, X, dl_cfg, feature_metadata):
    device = resolve_device(dl_cfg.training.device)

    numerical_columns = list(feature_metadata["numerical_columns"])
    categorical_columns = list(feature_metadata["categorical_columns"])

    numerical_tensor, categorical_tensor = build_feature_tensors(
        X=X,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns
    )

    dataset = TensorDataset(
        numerical_tensor,
        categorical_tensor
    )

    dataloader = DataLoader(
        dataset,
        batch_size=dl_cfg.dataloader_params.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=dl_cfg.dataloader_params.num_workers,
        pin_memory=dl_cfg.dataloader_params.pin_memory,
        persistent_workers=(
            dl_cfg.dataloader_params.persistent_workers
            and dl_cfg.dataloader_params.num_workers > 0
        ),
    )

    model = model.to(device)
    model.eval()

    predictions = []

    with torch.no_grad():
        for numerical_batch, categorical_batch in dataloader:
            numerical_batch = numerical_batch.to(device)
            categorical_batch = categorical_batch.to(device)
            logits = model(numerical_batch, categorical_batch)
            # dim=1 означает: ищем максимум по классам внутри каждой строки.
            # dim=0 -> идти по строкам сверху вниз
            # dim=1 -> идти по колонкам внутри строки
            batch_predictions = torch.argmax(logits, dim=1)
            predictions.append(batch_predictions.cpu())
    
    # Склейка
    predictions = torch.cat(predictions)
    
    # Возращаем в виде numpy результата, т.к. далее используется 
    # sklearn ф-ция accuracy_score .
    return predictions.numpy()
