from torch import nn

NETWORK_INPUT_SIZE = 342
NETWORK_DROPOUT = 0.3


class Network(nn.Module):
	def __init__(self, input_size=NETWORK_INPUT_SIZE, dropout=NETWORK_DROPOUT):
		super(Network, self).__init__()
		self.net = nn.Sequential(
			nn.Linear(input_size, 128),
			nn.BatchNorm1d(128),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(128, 64),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(64, 1),
		)

	def forward(self, x):
		return self.net(x).squeeze(-1)
