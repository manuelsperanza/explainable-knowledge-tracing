import torch
import torch.nn as nn
import torch.nn.functional as F


class DKVMNHeadGroup(nn.Module):
    def __init__(self, memory_size, memory_state_dim, is_write):
        super().__init__()
        self.memory_size = memory_size
        self.memory_state_dim = memory_state_dim
        self.is_write = is_write

        if self.is_write:
            self.erase_linear = nn.Linear(memory_state_dim, memory_state_dim)
            self.add_linear = nn.Linear(memory_state_dim, memory_state_dim)

    def addressing(self, control_input, memory_key):
        """
        control_input : (batch_size, key_dim)
        memory_key    : (memory_size, key_dim)
        returns       : (batch_size, memory_size)
        """
        # (batch_size, memory_size)
        sim = torch.matmul(control_input, memory_key.T)
        return F.softmax(sim, dim=-1)

    def read(self, memory_value, read_weight):
        """
        memory_value : (batch_size, memory_size, value_dim)
        read_weight  : (batch_size, memory_size)
        returns      : (batch_size, value_dim)
        """
        # (batch_size, 1, memory_size) x (batch_size, memory_size, value_dim)
        w = read_weight.unsqueeze(1)
        content = torch.bmm(w, memory_value).squeeze(1)
        return content

    def write(self, memory_value, control_input, write_weight):
        """
        memory_value  : (batch_size, memory_size, value_dim)
        control_input : (batch_size, value_dim)
        write_weight  : (batch_size, memory_size)
        returns       : (batch_size, memory_size, value_dim)
        """
        assert self.is_write
        erase = torch.sigmoid(self.erase_linear(control_input))   # (batch_size, value_dim)
        add   = torch.tanh(self.add_linear(control_input))         # (batch_size, value_dim)

        # (batch_size, memory_size, value_dim)
        w = write_weight.unsqueeze(2)                             # (batch_size, memory_size, 1)
        erase_matrix = torch.bmm(w, erase.unsqueeze(1))          # (batch_size, memory_size, value_dim)
        add_matrix   = torch.bmm(w, add.unsqueeze(1))

        new_memory = memory_value * (1 - erase_matrix) + add_matrix
        return new_memory


class DKVMN(nn.Module):
    def __init__(self, memory_size, key_dim, value_dim):
        super().__init__()
        self.memory_size = memory_size
        self.key_dim = key_dim
        self.value_dim = value_dim

        # Static key matrix (never updated during a sequence)
        self.memory_key = nn.Parameter(torch.randn(memory_size, key_dim) * 0.1)
        # Initial value matrix (learned, broadcast per batch)
        self.init_memory_value = nn.Parameter(torch.randn(memory_size, value_dim) * 0.1)

        self.key_head = DKVMNHeadGroup(memory_size, key_dim, is_write=False)
        self.value_head = DKVMNHeadGroup(memory_size, value_dim, is_write=True)

    def init_value_memory(self, batch_size):
        """Return a fresh value memory for a new batch."""
        return self.init_memory_value.unsqueeze(0).expand(batch_size, -1, -1).clone()

    def attention(self, control_input):
        return self.key_head.addressing(control_input, self.memory_key)

    def read(self, memory_value, correlation_weight):
        return self.value_head.read(memory_value, correlation_weight)

    def write(self, memory_value, correlation_weight, control_input):
        return self.value_head.write(memory_value, control_input, correlation_weight)
