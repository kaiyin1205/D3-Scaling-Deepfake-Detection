import os
import numpy as np
import pandas as pd
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
from tensorboardX import SummaryWriter
from tqdm import tqdm
from validate import validate
from data import create_dataloader
from earlystop import EarlyStopping
from networks.trainer import Trainer
from options.train_options import TrainOptions
import torch
import glob


"""Currently assumes jpg_prob, blur_prob 0 or 1"""
def get_val_opt():
    val_opt = TrainOptions().parse(print_options=False)
    val_opt.isTrain = False
    val_opt.no_resize = False
    val_opt.no_crop = False
    val_opt.serial_batches = True
    val_opt.data_label = 'val'
    val_opt.jpg_method = ['pil']
    if len(val_opt.blur_sig) == 2:
        b_sig = val_opt.blur_sig
        val_opt.blur_sig = [(b_sig[0] + b_sig[1]) / 2]
    if len(val_opt.jpg_qual) != 1:
        j_qual = val_opt.jpg_qual
        val_opt.jpg_qual = [int((j_qual[0] + j_qual[-1]) / 2)]

    return val_opt



if __name__ == '__main__':
    seed = 418
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    opt = TrainOptions().parse()
    val_opt = get_val_opt()
    # TODO: Your test/evaluation image folder containing "real" and "fake" subfolders
    val_data_root = [
    "dataset/test/biggan", 
    "dataset/test/crn", 
    "dataset/test/deepfake", 
    "dataset/test/gaugan", 
    "dataset/test/imle", 
    "dataset/test/san", 
    "dataset/test/seeingdark", 
    "dataset/test/stargan",
    "dataset/test/whichfaceisreal"
    ]

    val_data_root.extend(glob.glob("dataset/test/cyclegan/*"))
    val_data_root.extend(glob.glob("dataset/test/progan/*"))
    val_data_root.extend(glob.glob("dataset/test/stylegan/*"))
    val_data_root.extend(glob.glob("dataset/test/stylegan2/*"))

    # check
    print(f"Total validation folders: {len(val_data_root)}")

    # TODO: Your training data folders
    real_folders = glob.glob("dataset/train/*/0_real")
    fake_folders = glob.glob("dataset/train/*/1_fake")
    #check
    print(f"Found {len(real_folders)} real training folders and {len(fake_folders)} fake training folders.")

    data_loader = create_dataloader(opt, real_folders, fake_folders)

    # initialize detector
    model = Trainer(opt)

    # --- START OF FIX (UPDATED) ---
    resume_epoch = 8  # <--- Epoch bạn muốn load
    
    start_epoch = 0
    if resume_epoch is not None:
        print(f"Resuming from epoch {resume_epoch}...")
        
        load_filename = 'model_epoch_%s.pth' % resume_epoch
        #path = os.path.join(opt.checkpoints_dir, opt.name, load_filename)
        path = "/home/osama/D3/checkpoints/train_d3/checkpoints/model_epoch_8.pth"
        
        if os.path.exists(path):
            print(f"Found checkpoint at {path}")
            state_dict = torch.load(path, map_location='cpu') # Load vào CPU trước để tránh lỗi GPU
            
            # 1. Xử lý lệch tên (Prefix Mismatch)
            # File save lưu: "query.weight"
            # Model cần: "attention_head.query.weight"
            new_state_dict = {}
            for k, v in state_dict.items():
                # Nếu key bắt đầu bằng các layer của Attention Head, thêm prefix vào
                if k.startswith('query') or k.startswith('key') or k.startswith('value') or k.startswith('fc'):
                    new_key = 'attention_head.' + k
                    new_state_dict[new_key] = v
                else:
                    new_state_dict[k] = v
            
            # 2. Load với strict=False
            # strict=False giúp bỏ qua lỗi thiếu Backbone (Missing keys)
            # Nó chỉ load những gì trùng khớp (Head) và giữ nguyên Backbone gốc (CLIP)
            if hasattr(model.model, 'module'):
                msg = model.model.module.load_state_dict(new_state_dict, strict=False)
            else:
                msg = model.model.load_state_dict(new_state_dict, strict=False)
                
            print(f"Weights loaded successfully. Missing keys (expected for backbone): {len(msg.missing_keys)}")
            # print(f"Unexpected keys: {msg.unexpected_keys}") 
            
            start_epoch = resume_epoch + 1
        else:
            print(f"Checkpoint {path} not found! Training from scratch.")
            exit()
    # --- END OF FIX ---

    # initialize val datasets 
    val_loader_list = [] # a list of data loaders
    for root in val_data_root:
        # initialize training datasets
        real_folders = [os.path.join(root, "0_real")]
        fake_folders = [os.path.join(root, "1_fake")]
        #val_loader_list.append(create_dataloader(val_opt, real_folders, fake_folders))
        # 1. First, create the loader as usual
        base_loader = create_dataloader(val_opt, real_folders, fake_folders)
        
        # 2. Extract data by skipping every 10 items (e.g., 0, 10, 20, ...)
        # This way, we avoid only taking the head and evenly select 1/10 of the data
        indices = range(0, len(base_loader.dataset), 10)
        small_dataset = torch.utils.data.Subset(base_loader.dataset, indices)
        
        # 3. Rebuild the loader with the reduced dataset and add it to the list
        # num_workers=4 makes loading faster
        val_loader_list.append(torch.utils.data.DataLoader(
            small_dataset, 
            batch_size=val_opt.batch_size, 
            shuffle=False, 
            num_workers=4
        ))

    train_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "train"))
    val_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "val"))
        
    early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.001, verbose=True)
    start_time = time.time()
    print ("Length of data loader: %d" %(len(data_loader)))
    results_dict = {}
    # Sửa dòng này:
    for epoch in range(start_epoch, opt.niter):
        limit_step = len(data_loader) // 10
        for i, data in enumerate(tqdm(data_loader)):
            if i >= limit_step:
                break
            model.total_steps += 1
            model.set_input(data)
            model.optimize_parameters()

            if model.total_steps % opt.loss_freq == 0:
                print("Train loss: {} at step: {}".format(model.loss, model.total_steps))
                train_writer.add_scalar('loss', model.loss, model.total_steps)
                print("Iter time: ", ((time.time()-start_time)/model.total_steps))

        if epoch % opt.save_epoch_freq == 0:
            print('saving the model at the end of epoch %d' % (epoch))
            model.save_networks( 'model_epoch_best.pth' )
            model.save_networks( 'model_epoch_%s.pth' % epoch )

        # Validation
        model.eval()
        acc_list = []
        ap_list = []
        b_acc_list = []
        threshold_list = []
        y_pred_list = []
        y_true_list = []
        for i, val_loader in enumerate(val_loader_list):
            ap, r_acc0, f_acc0, acc, r_acc1, f_acc1, acc1, best_thres, y_pred, y_true = validate(model.model, val_loader, find_thres=True)
            acc_list.append(acc)
            ap_list.append(ap)
            b_acc_list.append(acc1)
            threshold_list.append(best_thres)
            val_writer.add_scalar('accuracy', acc, model.total_steps)
            val_writer.add_scalar('ap', ap, model.total_steps)
            print(f"(Val on {val_data_root[i]} @ epoch {epoch}) acc: {acc}; ap: {ap};r_acc0:{r_acc0}, f_acc0:{f_acc0}, r_acc1:{r_acc1}, f_acc1:{f_acc1}, acc1:{acc1}, best_thres:{best_thres}")
            y_pred_list.append(y_pred)
            y_true_list.append(y_true)


        ap_list.append(sum(ap_list) / len(val_loader_list))
        acc_list.append(sum(acc_list) / len(val_loader_list))
        b_acc_list.append(sum(b_acc_list) / len(val_loader_list))
        threshold_list.append(sum(threshold_list) / len(val_data_root))
        results_dict[f'epoch_{epoch}_ap'] = ap_list
        results_dict[f'epoch_{epoch}_acc'] = acc_list
        results_dict[f'epoch_{epoch}_b_acc'] = b_acc_list
        results_dict[f'epoch_{epoch}_b_threshold'] = threshold_list
        results_df = pd.DataFrame(results_dict)
        results_df.to_excel(os.path.join(opt.checkpoints_dir, opt.name, 'results.xlsx'), sheet_name='sheet1', index=False)
        print(f"(average Val on all dataset @ epoch {epoch}) acc: {acc_list[-1]}; ap: {ap_list[-1]}")
        np.savez(os.path.join(opt.checkpoints_dir, opt.name, f'y_pred_eval_{epoch}.npz'), *y_pred_list)
        np.savez(os.path.join(opt.checkpoints_dir, opt.name, f'y_true_eval_{epoch}.npz'), *y_true_list)
        
        # early stop using avg acc
        acc = acc_list[-1]
        early_stopping(acc, model)
        if early_stopping.early_stop:
            cont_train = model.adjust_learning_rate()
            if cont_train:
                print("Learning rate dropped by 10, continue training...")
                early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.002, verbose=True)
            else:
                print("Early stopping.")
                break
        model.train()

