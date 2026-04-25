Connect-AzAccount -Identity
Stop-AzVM -ResourceGroupName 'rg-research-galaxy' -Name 'vm-test2' -Force
