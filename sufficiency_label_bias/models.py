import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
import torchvision
from torchvision.models import ResNet18_Weights

class ResNet18(nn.Module):
    def __init__(self, n_outputs):
        super().__init__()
        self.resnet = torchvision.models.resnet18(weights = ResNet18_Weights.IMAGENET1K_V1)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, n_outputs)

    def forward(self, x):
        return self.resnet(x)

class BERT(torch.nn.Module):
    def __init__(self, n_outputs):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.1)
        self.n_outputs = n_outputs
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_outputs)

    def forward(self, x): 
        input_ids = x['input_ids']
        attention_mask = x['attention_mask']
        token_type_ids = x['token_type_ids']
        outputs = self.bert(input_ids=input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids)

        # Use the pooled output for classification tasks
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits
    
class MLP(nn.Module):
    def __init__(self, n_inputs, n_outputs, model_hparams):
        super(MLP, self).__init__()
        self.input = nn.Linear(n_inputs, model_hparams['mlp_width'])
        self.dropout = nn.Dropout(model_hparams['mlp_dropout'])
        self.hiddens = nn.ModuleList([
            nn.Linear(model_hparams['mlp_width'],model_hparams['mlp_width'])
            for _ in range(model_hparams['mlp_depth']-2)])
        self.output = nn.Linear(model_hparams['mlp_width'], n_outputs)
        self.n_outputs = n_outputs

    def forward(self, x):
        x = self.input(x)
        x = self.dropout(x)
        x = F.relu(x)
        for hidden in self.hiddens:
            x = hidden(x)
            x = self.dropout(x)
            x = F.relu(x)
        x = self.output(x)
        return x