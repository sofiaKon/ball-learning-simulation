# Git Workflow

## Main Rule

Do not work directly in the main branch.

## Branch Naming

Use clear branch names:

- feature/env-setup
- feature/3d-assets
- feature/reward-function
- feature/bc-training
- feature/rl-training
- docs/project-plan

## Daily Workflow

```bash
git checkout main
git pull
git checkout -b feature/task-name
```
## Work on the task

|`git status`                                    |
|----------------------------------------------- |
| когда хочешь понять, что изменилось            |
|`git add`                                       |
|----------------------------------------------- |
| когда выбрала файлы для сохранения             |
|`git commit`                                    |
|----------------------------------------------- |
| когда хочешь сохранить логический кусок работы |
|`git push`                                      |
|----------------------------------------------  |
| когда хочешь отправить изменения на GitHub     |
|`git pull`                                      |
|----------------------------------------------- |
|  когда хочешь забрать изменения с GitHub       |
|`git checkout -b`                               |
|----------------------------------------------- |
| когда начинаешь новую задачу                   |
|`git merge`                                     |
|----------------------------------------------  |
| когда объединяешь готовую ветку с основной     |
|`pull request`                                  |
|----------------------------------------------- |
|когда хочешь безопасно добавить изменения в main|

