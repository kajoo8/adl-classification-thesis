import papermill as pm
import os

def find_ipynb_files(directory):
    ipynb_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".ipynb"):
                ipynb_files.append(os.path.join(root, file))
    return ipynb_files

def execute_ipynb_files(ipynb_list):
    for notebook_path in ipynb_list:
        try:
            # get notebook dirname
            notebook_dir = os.path.dirname(notebook_path)
            os.chdir(notebook_dir)
            
            pm.execute_notebook(notebook_path, notebook_path)

            print(f"\nExecuted notebook: {notebook_path}\n")

        except Exception as e:
            print(f"\nFailed to execute {notebook_path}: {e}\n")

path = "C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\gru\\model3_5"
ipynb_list = find_ipynb_files(path)
print(ipynb_list)
execute_ipynb_files(ipynb_list)

# not1 = "C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model2_4\\model2_4.ipynb"
# not2 = "C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model2_5\\model2_5.ipynb"
# not3 = "C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model3_4\\model3_4.ipynb"
# not4 = "C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model3_5\\model3_5.ipynb"

# os.chdir("C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model2_4")
# pm.execute_notebook(not1, not1)
# print(f"\\n Executed notebook\\n")

# os.chdir("C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model2_5")
# pm.execute_notebook(not2, not2)
# print(f"\\n Executed notebook\\n")

# os.chdir("C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model3_4")
# pm.execute_notebook(not3, not3)
# print(f"\\n Executed notebook\\n")

# os.chdir("C:\\Users\\jezna\\Desktop\\mgr\\notebooks\\model-training\\model3_5")
# pm.execute_notebook(not4, not4)
# print(f"\\n Executed notebook\\n")


print("All notebooks have been executed.")