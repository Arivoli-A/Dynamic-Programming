# Dynamic Programming for Door and Key Environment

This project was completed as part of **ECE 276B – Planning and Learning in Robotics**, taught by **Prof. Nikolai Atanasov** at the **University of California, San Diego**. The work presents a generalized **dynamic programming (DP) algorithm** for solving a structured, grid-based **Door and Key** environment, where the agent must plan over constraints such as locked doors and required key dependencies.

---
## Environment Overview

- **Grid size:** 5x5, 6x6, 8x8, 10x10 

- **Entities:**
  - **Agent**: Navigates the grid (can move up, down, left, right)
  - **Keys**: Must be collected before opening doors
  - **Doors**: Locked doors open only when the key is collected
  - **Goal**: Reach a target location

- **Variants**:
  - Multiple doors and keys
  - Multiple valid paths

<p align="center">
  <img src="env10x10.png" alt="Environment Example" width="400"/>
</p>

---

## Scenario 1 : Known Environment


We consider the scenario where the locations of the key and the goal are known **a priori**. 


<table>
  <tr align='center'>
    <td align="center">
      <img src="gif/known_env/doorkey-8x8-normal.gif" alt="Policy 1" width="400"/>
      <br/>
      <b>8x8-normal</b>
    </td>
    <td align="center">
      <img src="gif/known_env/doorkey-6x6-shortcut.gif" alt="Policy 2" width="400"/>
      <br/>
      <b>6x6-shortcut</b>
    </td>
    <td align="center">
      <img src="gif/known_env/doorkey-5x5-normal.gif" alt="Policy 2" width="400"/>
      <br/>
      <b>5x5-normal</b>
    </td>
  </tr>
</table>


---

## Scenario 2 : Random Environment

We consider the case where the locations of the key and the goal are randomized. The objective is to train a **single generalized policy** that performs well across all 10×10 environments.

<table>
  <tr>
    <td align="center">
      <img src="gif/random_env/DoorKey-10x10-9.gif" alt="Policy 1" width="300"/>
      <br/>
      <b>Policy in Environment 9</b>
    </td>
    <td align="center">
      <img src="gif/random_env/DoorKey-10x10-14.gif" alt="Policy 2" width="300"/>
      <br/>
      <b>Policy in Environment 14</b>
    </td>
    <td align="center">
      <img src="gif/random_env/DoorKey-10x10-24.gif" alt="Policy 2" width="300"/>
      <br/>
      <b>Policy in Environment 24</b>
    </td>
    <td align="center">
      <img src="gif/random_env/DoorKey-10x10-35.gif" alt="Policy 2" width="300"/>
      <br/>
      <b>Policy in Environment 35</b>
    </td>
  </tr>
</table>

---
