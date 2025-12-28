# adapted from https://github.com/CompVis/taming-transformers

import argparse
import ast
import datetime
import glob
import importlib
import inspect
import os
import sys
from functools import lru_cache

from omegaconf import OmegaConf
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import random_split, DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning.utilities import rank_zero_only
import pytorch_lightning.loggers as pl_loggers

from taming.data.utils import custom_collate

try:
    from pytorch_lightning.loggers import TestTubeLogger as _LegacyTestTubeLogger
except (ImportError, ModuleNotFoundError):
    from pytorch_lightning.loggers import TensorBoardLogger as _TensorBoardLogger

    class _LegacyTestTubeLogger(_TensorBoardLogger):
        """Backward compatible TestTubeLogger shim built on TensorBoardLogger."""

        def __init__(
            self,
            save_dir,
            name="default",
            version=None,
            create_git_tag=False,
            default_hp_metric=True,
            **kwargs,
        ):
            super().__init__(save_dir=save_dir, name=name, version=version, **kwargs)
            self._create_git_tag = create_git_tag
            self._default_hp_metric = default_hp_metric

    setattr(pl_loggers, "TestTubeLogger", _LegacyTestTubeLogger)
else:
    setattr(pl_loggers, "TestTubeLogger", _LegacyTestTubeLogger)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        lowered = v.lower()
        if lowered in ("yes", "true", "t", "y", "1"):
            return True
        if lowered in ("no", "false", "f", "n", "0"):
            return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _maybe_eval(value):
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return stripped
        lowered = stripped.lower()
        if lowered in ("none", "null"):
            return None
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        try:
            return ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return stripped
    return value


@lru_cache(maxsize=1)
def _trainer_default_arguments():
    defaults = {}
    signature = inspect.signature(Trainer.__init__)
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        default = None if parameter.default is inspect._empty else parameter.default
        defaults[name] = default
    return defaults


def add_trainer_args(parser):
    defaults = _trainer_default_arguments()
    existing_options = {
        option for action in parser._actions for option in action.option_strings
    }
    for name, default in defaults.items():
        option = f"--{name}"
        if option in existing_options:
            continue
        kwargs = {"default": default}
        if isinstance(default, bool):
            kwargs.update({"nargs": "?", "const": True, "type": _maybe_eval})
        else:
            kwargs["type"] = _maybe_eval
        parser.add_argument(option, **kwargs)
    if "--gpus" not in existing_options:
        parser.add_argument(
            "--gpus",
            type=str,
            default=None,
            help="Backward compatible GPU flag mapped to accelerator/devices.",
        )
    return parser


def _convert_gpus_to_devices(gpus_value):
    if gpus_value is None:
        return None
    if isinstance(gpus_value, str):
        stripped = gpus_value.strip()
        if stripped == "":
            return None
        lowered = stripped.lower()
        if lowered in {"-1", "all"}:
            return -1
        if lowered == "auto":
            return "auto"
        parts = [p.strip() for p in stripped.split(",") if p.strip()]
        if len(parts) == 1:
            try:
                return int(parts[0])
            except ValueError:
                return stripped
        try:
            return [int(p) for p in parts]
        except ValueError:
            return parts
    return gpus_value


def _count_devices(devices):
    if devices is None:
        return 0
    if isinstance(devices, int):
        if devices == -1:
            if torch.cuda.is_available():
                return torch.cuda.device_count()
            cpu_count = os.cpu_count()
            return cpu_count or 1
        return max(devices, 0)
    if isinstance(devices, str):
        stripped = devices.strip()
        if stripped == "":
            return 0
        lowered = stripped.lower()
        if lowered == "auto":
            if torch.cuda.is_available():
                return torch.cuda.device_count()
            cpu_count = os.cpu_count()
            return cpu_count or 1
        parts = [p.strip() for p in stripped.split(",") if p.strip()]
        if len(parts) > 1:
            return len(parts)
        try:
            return max(int(parts[0]), 0)
        except ValueError:
            return 0
    if isinstance(devices, (list, tuple, set, range)):
        return len(list(devices))
    return 0


def normalize_trainer_devices(trainer_config):
    gpu_value = trainer_config.pop("gpus", None)
    distributed_backend = trainer_config.pop("distributed_backend", None)
    if gpu_value is not None:
        converted = _convert_gpus_to_devices(gpu_value)
        if _count_devices(converted) > 0 or (
            isinstance(converted, str) and converted.strip()
        ):
            trainer_config["devices"] = converted
            trainer_config.setdefault("accelerator", "gpu")
        else:
            trainer_config.pop("devices", None)
    devices = trainer_config.get("devices")
    accelerator = trainer_config.get("accelerator")
    using_gpu = False
    if isinstance(accelerator, str) and accelerator.lower() in {"gpu", "cuda", "mps"}:
        using_gpu = True
    device_count = _count_devices(devices)
    if device_count > 0:
        using_gpu = True
    if using_gpu and device_count > 1:
        trainer_config.setdefault("strategy", "ddp_find_unused_parameters_true")
    if (
        distributed_backend
        and "strategy" not in trainer_config
        and using_gpu
    ):
        trainer_config["strategy"] = distributed_backend
    strategy = trainer_config.get("strategy")
    if isinstance(strategy, str) and strategy.lower() == "ddp":
        trainer_config["strategy"] = "ddp_find_unused_parameters_true"
    return using_gpu, gpu_value if gpu_value is not None else devices


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def get_parser(**parser_kwargs):
    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
        "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument("-p", "--project", help="name of new or path to existing project")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="path passed to Trainer.fit via ckpt_path",
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=23,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )

    return parser


def nondefault_trainer_args(opt):
    defaults = _trainer_default_arguments()
    changed = []
    for key, default in defaults.items():
        if not hasattr(opt, key):
            continue
        if getattr(opt, key) != default:
            changed.append(key)
    return sorted(changed)


def instantiate_from_config(config):
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


class WrappedDataset(Dataset):
    """Wraps an arbitrary object with __len__ and __getitem__ into a pytorch dataset"""
    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class CIFAR10Base(Dataset):
    """
    Return dict: {"image": tensor in [-1, 1]}  to match taming's training code.
    """
    def __init__(self, data_root: str, train: bool, size: int = 32, download: bool = True, random_flip: bool = False):
        tfms = []
        if size != 32:
            tfms.append(transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC))
        if train and random_flip:
            tfms.append(transforms.RandomHorizontalFlip())
        tfms += [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1, 1]
        ]
        self.t = transforms.Compose(tfms)
        self.ds = torchvision.datasets.CIFAR10(
            root=data_root, train=train, download=download, transform=self.t
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, _ = self.ds[idx]
        if isinstance(x, torch.Tensor) and x.ndim == 3:
            x = x.permute(1, 2, 0).contiguous()
        return {"image": x}


class CIFAR10Train(CIFAR10Base):
    def __init__(self, data_root: str, size: int = 32, download: bool = True):
        super().__init__(data_root=data_root, train=True, size=size, download=download, random_flip=True)


class CIFAR10Test(CIFAR10Base):
    def __init__(self, data_root: str, size: int = 32, download: bool = True):
        super().__init__(data_root=data_root, train=False, size=size, download=download, random_flip=False)



class DataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, batch_size, train=None, validation=None, test=None,
                 wrap=False, num_workers=None):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size*2
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = self._val_dataloader
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = self._test_dataloader
        self.wrap = wrap

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            instantiate_from_config(data_cfg)

    def setup(self, stage=None):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)
        if self.wrap:
            for k in self.datasets:
                self.datasets[k] = WrappedDataset(self.datasets[k])

    def _train_dataloader(self):
        return DataLoader(self.datasets["train"], batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True, collate_fn=custom_collate)

    def _val_dataloader(self):
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)

    def _test_dataloader(self):
        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)


class SetupCallback(Callback):
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config, lightning_config):
        super().__init__()
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.lightning_config = lightning_config

    def on_pretrain_routine_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # Create logdirs and save configs
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            print("Project config")
            print(self.config.pretty())
            OmegaConf.save(self.config,
                           os.path.join(self.cfgdir, "{}-project.yaml".format(self.now)))

            print("Lightning config")
            print(self.lightning_config.pretty())
            OmegaConf.save(OmegaConf.create({"lightning": self.lightning_config}),
                           os.path.join(self.cfgdir, "{}-lightning.yaml".format(self.now)))

        else:
            # ModelCheckpoint callback created log directory --- remove it
            if not self.resume and os.path.exists(self.logdir):
                dst, name = os.path.split(self.logdir)
                dst = os.path.join(dst, "child_runs", name)
                os.makedirs(os.path.split(dst)[0], exist_ok=True)
                try:
                    os.rename(self.logdir, dst)
                except FileNotFoundError:
                    pass


class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True):
        super().__init__()
        self.batch_freq = batch_frequency
        self.max_images = max_images
        self.logger_log_images = {
            pl.loggers.WandbLogger: self._wandb,
            pl.loggers.TestTubeLogger: self._testtube,
        }
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp

    @rank_zero_only
    def _wandb(self, pl_module, images, batch_idx, split):
        raise ValueError("No way wandb")
        grids = dict()
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grids[f"{split}/{k}"] = wandb.Image(grid)
        pl_module.logger.experiment.log(grids)

    @rank_zero_only
    def _testtube(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid+1.0)/2.0 # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=4)

            grid = (grid+1.0)/2.0 # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0,1).transpose(1,2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid*255).astype(np.uint8)
            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                k,
                global_step,
                current_epoch,
                batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

    def log_img(self, pl_module, batch, batch_idx, split="train"):
        if (self.check_frequency(batch_idx) and  # batch_idx % self.batch_freq == 0
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, pl_module=pl_module)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, batch_idx):
        if (batch_idx % self.batch_freq) == 0 or (batch_idx in self.log_steps):
            try:
                self.log_steps.pop(0)
            except IndexError:
                pass
            return True
        return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.log_img(pl_module, batch, batch_idx, split="val")



if __name__ == "__main__":
    # custom parser to specify config files, train, test and debug mode,
    # postfix, resume.
    # `--key value` arguments are interpreted as arguments to the trainer.
    # `nested.key=value` arguments are interpreted as config parameters.
    # configs are merged from left-to-right followed by command line parameters.

    # model:
    #   base_learning_rate: float
    #   target: path to lightning module
    #   params:
    #       key: value
    # data:
    #   target: main.DataModuleFromConfig
    #   params:
    #      batch_size: int
    #      wrap: bool
    #      train:
    #          target: path to train dataset
    #          params:
    #              key: value
    #      validation:
    #          target: path to validation dataset
    #          params:
    #              key: value
    #      test:
    #          target: path to test dataset
    #          params:
    #              key: value
    # lightning: (optional, has sane defaults and can be specified on cmdline)
    #   trainer:
    #       additional arguments to trainer
    #   logger:
    #       logger to instantiate
    #   modelcheckpoint:
    #       modelcheckpoint to instantiate
    #   callbacks:
    #       callback1:
    #           target: importpath
    #           params:
    #               key: value

    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    # add cwd for convenience and to make classes in this file available when
    # running as `python main.py`
    # (in particular `main.DataModuleFromConfig`)
    sys.path.append(os.getcwd())

    parser = get_parser()
    parser = add_trainer_args(parser)

    opt, unknown = parser.parse_known_args()
    if opt.name and opt.resume:
        raise ValueError(
            "-n/--name and -r/--resume cannot be specified both."
            "If you want to resume training in a new log folder, "
            "use -n/--name in combination with --resume_from_checkpoint"
        )
    resume_ckpt = opt.resume_from_checkpoint
    if opt.resume:
        if not os.path.exists(opt.resume):
            raise ValueError("Cannot find {}".format(opt.resume))
        if os.path.isfile(opt.resume):
            paths = opt.resume.split("/")
            idx = len(paths)-paths[::-1].index("logs")+1
            logdir = "/".join(paths[:idx])
            ckpt = opt.resume
        else:
            assert os.path.isdir(opt.resume), opt.resume
            logdir = opt.resume.rstrip("/")
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

        resume_ckpt = ckpt
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs+opt.base
        _tmp = logdir.split("/")
        nowname = _tmp[_tmp.index("logs")+1]
    else:
        if opt.name:
            name = "_"+opt.name
        elif opt.base:
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_"+cfg_name
        else:
            name = ""
        nowname = now+name+opt.postfix
        logdir = os.path.join("logs", nowname)

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    seed_everything(opt.seed)
    trainer = None
    opt.resume_from_checkpoint = resume_ckpt

    try:
        # init and save configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        lightning_config = config.pop("lightning", OmegaConf.create())
        trainer_config = lightning_config.get("trainer", OmegaConf.create())
        trainer_config = OmegaConf.to_container(trainer_config, resolve=True)
        if trainer_config is None:
            trainer_config = {}
        for k in nondefault_trainer_args(opt):
            trainer_config[k] = getattr(opt, k)
        if getattr(opt, "gpus", None) is not None:
            trainer_config["gpus"] = opt.gpus
        config_resume = trainer_config.pop("resume_from_checkpoint", None)
        if resume_ckpt is None:
            resume_ckpt = config_resume
        opt.resume_from_checkpoint = resume_ckpt
        using_gpu, gpuinfo = normalize_trainer_devices(trainer_config)
        cpu = not using_gpu
        if using_gpu and gpuinfo is not None:
            print(f"Running on GPUs {gpuinfo}")
        device_count = _count_devices(trainer_config.get("devices"))
        ngpu = device_count if using_gpu and device_count > 0 else 1
        accumulate_grad_batches = trainer_config.get("accumulate_grad_batches", 1) or 1
        trainer_config["accumulate_grad_batches"] = accumulate_grad_batches
        print(f"accumulate_grad_batches = {accumulate_grad_batches}")
        lightning_config.trainer = OmegaConf.create(trainer_config)

        # model
        model = instantiate_from_config(config.model)

        # trainer and callbacks
        trainer_kwargs = dict()

        # default logger configs
        # NOTE wandb < 0.10.0 interferes with shutdown
        # wandb >= 0.10.0 seems to fix it but still interferes with pudb
        # debugging (wrongly sized pudb ui)
        # thus prefer testtube for now
        default_logger_cfgs = {
            "wandb": {
                "target": "pytorch_lightning.loggers.WandbLogger",
                "params": {
                    "name": nowname,
                    "save_dir": logdir,
                    "offline": opt.debug,
                    "id": nowname,
                }
            },
            "testtube": {
                "target": "pytorch_lightning.loggers.TestTubeLogger",
                "params": {
                    "name": "testtube",
                    "save_dir": logdir,
                }
            },
        }
        default_logger_cfg = default_logger_cfgs["testtube"]
        logger_cfg = lightning_config.get("logger", OmegaConf.create())
        logger_cfg = OmegaConf.merge(default_logger_cfg, logger_cfg)
        trainer_kwargs["logger"] = instantiate_from_config(logger_cfg)

        # modelcheckpoint - use TrainResult/EvalResult(checkpoint_on=metric) to
        # specify which metric is used to determine best models
        default_modelckpt_cfg = {
            "target": "pytorch_lightning.callbacks.ModelCheckpoint",
            "params": {
                "dirpath": ckptdir,
                "filename": "{epoch:06}",
                "verbose": True,
                "save_last": True,
            }
        }
        if hasattr(model, "monitor"):
            print(f"Monitoring {model.monitor} as checkpoint metric.")
            default_modelckpt_cfg["params"]["monitor"] = model.monitor
            default_modelckpt_cfg["params"]["save_top_k"] = 3

        modelckpt_cfg = lightning_config.get("modelcheckpoint", OmegaConf.create())
        modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, modelckpt_cfg)
        checkpoint_callback = instantiate_from_config(modelckpt_cfg)

        # add callback which sets up log directory
        default_callbacks_cfg = {
            "setup_callback": {
                "target": "main.SetupCallback",
                "params": {
                    "resume": opt.resume,
                    "now": now,
                    "logdir": logdir,
                    "ckptdir": ckptdir,
                    "cfgdir": cfgdir,
                    "config": config,
                    "lightning_config": lightning_config,
                }
            },
            "image_logger": {
                "target": "main.ImageLogger",
                "params": {
                    "batch_frequency": 750,
                    "max_images": 4,
                    "clamp": True
                }
            },
            "learning_rate_logger": {
                "target": "main.LearningRateMonitor",
                "params": {
                    "logging_interval": "step",
                    #"log_momentum": True
                }
            },
        }
        callbacks_cfg = lightning_config.get("callbacks", OmegaConf.create())
        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        callbacks = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]
        callbacks.append(checkpoint_callback)
        trainer_kwargs["callbacks"] = callbacks

        trainer = Trainer(**trainer_config, **trainer_kwargs)

        # data
        data = instantiate_from_config(config.data)
        # NOTE according to https://pytorch-lightning.readthedocs.io/en/latest/datamodules.html
        # calling these ourselves should not be necessary but it is.
        # lightning still takes care of proper multiprocessing though
        data.prepare_data()
        data.setup()

        # configure learning rate
        bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
        model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
        print("Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
            model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))

        # allow checkpointing via USR1
        def melk(*args, **kwargs):
            # run all checkpoint hooks
            if trainer.global_rank == 0:
                print("Summoning checkpoint.")
                ckpt_path = os.path.join(ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)

        def divein(*args, **kwargs):
            if trainer.global_rank == 0:
                import pudb; pudb.set_trace()

        import signal
        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)

        # run
        fit_kwargs = {"datamodule": data}
        if resume_ckpt:
            fit_kwargs["ckpt_path"] = resume_ckpt
        if opt.train:
            try:
                trainer.fit(model, **fit_kwargs)
            except Exception:
                melk()
                raise
        interrupted = getattr(trainer, "interrupted", False)
        if not opt.no_test and not interrupted:
            trainer.test(model=model, datamodule=data)
    except Exception:
        if opt.debug and trainer is not None and trainer.global_rank==0:
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        # move newly created debug project to debug_runs
        if opt.debug and not opt.resume and trainer is not None and trainer.global_rank==0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
