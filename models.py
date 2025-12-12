import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):

    def __init__(self, in_channel, out_channel, stride=1):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3,padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channel != out_channel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channel,  out_channel,kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channel)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)   
        out = self.bn2(out)
        shortcut = self.shortcut(x)
        out = out + shortcut
        out = F.relu(out)
        return out





class Stage3Blocks(nn.Module):
    def __init__(self, in_channel, out_channel, first_stride):
        super().__init__()
        self.block1 = BasicBlock(in_channel, out_channel, stride=first_stride)
        self.block2 = BasicBlock(out_channel, out_channel, stride=1)
        self.block3 = BasicBlock(out_channel, out_channel, stride=1)

    def forward(self, x):
        x = self.block1(x)  
        x = self.block2(x)  
        x = self.block3(x)  
        return x



class ResNet20(nn.Module):

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.stem_relu = nn.ReLU(inplace=True)

        self.stage1 = Stage3Blocks(in_channel=16, out_channel=16, first_stride=1)
        self.stage2 = Stage3Blocks(in_channel=16, out_channel=32, first_stride=2)
        self.stage3 = Stage3Blocks(in_channel=32, out_channel=64, first_stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)


    def forward(self, x):
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        x = self.avgpool(x)        
        x = torch.flatten(x, 1)     
        x = self.fc(x)            
        return x




def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def demo_trace() -> None:
    model = ResNet20(num_classes=10)
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    print(model)
    print("Output:", y.shape)
    print("Trainable params: {:.2f}K".format(_count_params(model)/1e3))


if __name__ == "__main__":
    demo_trace()
