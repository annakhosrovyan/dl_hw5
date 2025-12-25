import os
import sys
import glob
from random import shuffle
from config import config

if len(sys.argv) == 2 and sys.argv[1] == '-t':
    sys.argv[1] = 'test'

class Preprocessing:
    def __init__(self):
        self.dir_name = config['data_dir']
        self.input_len = int(config['input_len'])
        self.commands = []
        self.command_to_index = {}
        self.num_classes = 0

    def create_iterators(self):
        train_files, val_files, test_files = self.create_file_lists()
        self.train_dataset = self.make_tf_dataset_from_list(train_files)
        self.val_dataset = self.make_tf_dataset_from_list(val_files, True)
        self.test_dataset = self.make_tf_dataset_from_list(test_files)
        return self.train_dataset, self.val_dataset, self.test_dataset

    def create_file_lists(self):
        test_files = self.get_files_from_txt(which_txt='testing_list.txt')
        val_files = self.get_files_from_txt(which_txt='validation_list.txt')
        filenames = glob.glob(os.path.join(self.dir_name, '*/**.wav'), recursive=True)
        filenames = [f for f in filenames if 'background_noise' not in f]
        train_files = list(set(filenames) - set(val_files) - set(test_files))
        shuffle(train_files)
        self.commands = self.get_commands()
        self.command_to_index = {c: i for i, c in enumerate(sorted(self.commands))}
        self.num_classes = len(self.commands)
        print('len(train_data)', len(train_files))
        print('len(test_data)', len(test_files))
        print('len(val_data)', len(val_files))
        print('commands:', self.commands)
        print('number of commands:', len(self.commands))
        return train_files, val_files, test_files

    def get_files_from_txt(self, which_txt):
        if which_txt not in ('testing_list.txt', 'validation_list.txt'):
            raise ValueError('which_txt must be testing_list.txt or validation_list.txt')
        txt_path = os.path.join(self.dir_name, which_txt)
        if not os.path.exists(txt_path):
            raise FileNotFoundError(txt_path)
        with open(txt_path, 'r') as f:
            rel_paths = [line.strip() for line in f if line.strip()]
        paths = [os.path.join(self.dir_name, p) for p in rel_paths]
        shuffle(paths)
        return paths

    def get_commands(self):
        dirs = glob.glob(os.path.join(self.dir_name, "*", ""))
        commands = [os.path.split(os.path.split(d)[0])[1] for d in dirs if 'background' not in d]
        return sorted(list(set(commands)))

    def get_label(self, file_path):
        label_name = os.path.split(os.path.dirname(file_path))[1]
        if not self.command_to_index:
            self.commands = self.get_commands()
            self.command_to_index = {c: i for i, c in enumerate(sorted(self.commands))}
            self.num_classes = len(self.commands)
        if label_name not in self.command_to_index:
            raise ValueError(label_name)
        return self.command_to_index[label_name]

    def make_tf_dataset_from_list(self, filenames_list, is_validation=False):
        return filenames_list

    def map_get_waveform_and_label(self, file_path):
        label = self.get_label(file_path)
        return file_path, label

    def map_add_padding(self, audio, label):
        return [audio, label]

    def add_paddings(self, wav):
        return wav
