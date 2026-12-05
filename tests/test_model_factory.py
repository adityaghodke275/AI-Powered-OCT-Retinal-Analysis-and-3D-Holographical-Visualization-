import torch
from src.classification.model import build_model,get_device,SUPPORTED_MODELS

def main():
    device=get_device(); x=torch.randn(1,1,224,224,device=device)
    for name in SUPPORTED_MODELS:
        print("Testing",name)
        model=build_model(name,pretrained=False,num_classes=4,in_channels=1).to(device).eval()
        with torch.inference_mode(): output=model(x)
        print("Output shape:",tuple(output.shape),"Parameters:",sum(p.numel() for p in model.parameters()))
        assert tuple(output.shape)==(1,4)
        del model,output
        if device.type=="cuda": torch.cuda.empty_cache()
    print("ALL MODEL FACTORY TESTS PASSED")
if __name__=="__main__": main()
