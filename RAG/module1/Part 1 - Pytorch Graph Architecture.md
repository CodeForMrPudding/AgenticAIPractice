
### 1. The Core Paradigm: Define-by-Run

Unlike "Static Graph" frameworks (TensorFlow 1.x) where you define a blueprint before running data through it, PyTorch uses a **Dynamic Computational Graph** (Define-by-Run).

- **Analogy:** Interpreted vs. Compiled code.
    
- **Mechanism:** The graph is built _implicitly_ and _on-the-fly_ as you execute Python code.
    
- **Implication:** Every single forward pass creates a brand new graph. This is why you can use standard Python control flow (`if`, `for`) inside your model—the graph just records whatever branch you took.
    

### 2. The Nodes of the Graph

The computational graph is a **DAG** (Directed Acyclic Graph). To understand it, you must distinguish between the "User Object" and the "Engine Object".

#### A. The `Tensor` (The User Object)

This is the Python object you interact with. It is a wrapper around a C++ class (usually `at::Tensor`).

- **`data`**: The actual numerical payload (pointer to memory block).
    
- **`requires_grad`**: Boolean flag. If `True`, the Autograd engine starts tracking every operation performed on this tensor.
    
- **`grad`**: Stores the accumulated gradients (same shape as `data`).
    
- **`grad_fn`**: **(CRITICAL)** The "Backwards Pointer." It points to the `Function` (node) that created this tensor.
    

#### B. The `Node` (The Engine Object)

Often called `grad_fn` in Python or `Node` in C++.

- These are the actual vertices of the graph.
    
- **Creation:** When you perform an operation (e.g., `z = x * y`), PyTorch instantly instantiates a `MulBackward` node.
    
- **Responsibility:** It knows the formula to compute the gradient for that specific operation.
    
- **Edges:** It holds pointers to the `Nodes` of its inputs (the parents).
    

### 3. Visualizing the Graph Construction

Let's trace `z = x * y + b`.

```
x = torch.tensor([2.0], requires_grad=True) # Leaf
y = torch.tensor([3.0], requires_grad=True) # Leaf
b = torch.tensor([1.0], requires_grad=True) # Leaf

# Step 1: Multiplication
# A 'MulBackward' node is created.
# 'temp' points to this node via temp.grad_fn

temp = x * y 

# Step 2: Addition
# An 'AddBackward' node is created.
# 'z' points to this node via z.grad_fn
z = temp + b 
```

**The Resulting DAG:**

- **Roots (Output):** `z` (The start of backprop).
    
- **Leaves (Inputs):** `x`, `y`, `b` (The end of backprop).
    
- **Edges:**
    
    - `z.grad_fn` $\rightarrow$ `AddBackward`
        
    - `AddBackward.next_functions` $\rightarrow$ (`MulBackward`, `b.accumulator`)
        
    - `MulBackward.next_functions` $\rightarrow$ (`x.accumulator`, `y.accumulator`)
        

### 4. Leaf Tensors vs. Intermediate Tensors

Understanding this distinction is vital for debugging "None" gradients.

- **[[Leaf Tensor]]:** A tensor that is **not** the result of an operation tracked by autograd.
    
    - Usually your Model Weights (`nn.Parameter`) or Input Data.
        
    - Has `grad_fn = None`.
        
    - _Only leaf tensors have their `.grad` attribute populated by default._
        
- **[[Intermediate Tensor]]:** The result of an operation (like `temp` or `z` above).
    
    - Has a `grad_fn`.
        
    - **Memory Optimization:** Their `.grad` is discarded immediately after backprop to save memory (unless you call `.retain_grad()`).
        

---

### **Summary of Part 1**

- PyTorch builds a DAG of **Function Nodes** as you run the code.
    
- The `Tensor` objects are just handles; the `grad_fn` attributes are the ropes that tie the graph together.
    
- The graph is destroyed and rebuilt every iteration.
    

---
